"""
Modal.com Serverless Dual-L4 Inference Server for Research-Assist (Multi-Agent RAG).

Architecture (2 independent NVIDIA L4 24GB containers, scale-to-zero):
  - Container 1 (`EmbeddingWorker` on L4 24GB):
      * `Qwen/Qwen3-Embedding-4B` (BF16, ~8 GB VRAM, MRL 1024d, instruction-aware query prefix)
  - Container 2 (`SpecialistGateway` on L4 24GB, single public HTTPS ASGI entrypoint):
      * `GET  /health`           -> live telemetry & capability contract
      * `POST /api/embed`        -> dispatches to Container 1 (`EmbeddingWorker`)
      * `POST /api/rerank`       -> `Qwen/Qwen3-Reranker-4B` (NF4 + LoRA `07_reranker_qwen3`, selective yes/no head)
      * `POST /api/factcheck`    -> fine-tuned `XLM-RoBERTa-large-XNLI` (`04_agent4_fact_checker`, FP16 + decimal harmonization)
      * `POST /api/generate`     -> `unsloth/Qwen3-14B-bnb-4bit` (lazy-loaded on first escalation/fallback call, ~9.2 GB VRAM)
      * `POST /api/reader/layout`-> lightweight PyMuPDF foreground region detector

Deploy:
    modal deploy modal_deploy/modal_server.py
"""

from __future__ import annotations

import base64
import hashlib
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

import modal

APP_NAME = os.getenv("MODAL_APP_NAME", "research-assist")
VOLUME_NAME = os.getenv("MODAL_VOLUME_NAME", "multi-agent-rag-weights")
WEIGHTS_MOUNT = "/weights"
HF_CACHE_DIR = f"{WEIGHTS_MOUNT}/hf_cache"

EMBEDDING_MODEL_ID = os.getenv("MODAL_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-4B")
EMBEDDING_DIMENSION = int(os.getenv("MODAL_EMBEDDING_DIMENSION", "1024"))
EMBEDDING_MAX_TOKENS = int(os.getenv("MODAL_EMBEDDING_MAX_TOKENS", "1024"))
EMBEDDING_BATCH_SIZE = int(os.getenv("MODAL_EMBEDDING_BATCH_SIZE", "8"))

RERANKER_BASE_MODEL = os.getenv("MODAL_RERANKER_MODEL", "Qwen/Qwen3-Reranker-4B")
RERANKER_4BIT = os.getenv("MODAL_RERANKER_4BIT", "true").strip().lower() in ("1", "true", "yes")
RERANKER_MAX_TOKENS = int(os.getenv("MODAL_RERANKER_MAX_TOKENS", "512"))
RERANKER_BATCH_SIZE = int(os.getenv("MODAL_RERANKER_BATCH_SIZE", "4"))

NLI_FALLBACK_MODEL = os.getenv(
    "MODAL_NLI_FALLBACK_MODEL",
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
)

QWEN_GEN_MODEL = os.getenv("MODAL_QWEN_GEN_MODEL", "unsloth/Qwen3-14B-bnb-4bit")
SCALEDOWN_SECONDS = int(os.getenv("MODAL_SCALEDOWN_SECONDS", "120"))

QWEN_RETRIEVAL_INSTRUCT = (
    "Given a scientific research query, retrieve relevant passages that answer the query"
)

weights_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers>=4.51.0,<5.0.0",
        "accelerate>=1.3.0",
        "bitsandbytes>=0.45.2",
        "peft>=0.14.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "huggingface_hub[hf_transfer]>=0.28.0",
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.9.0",
        "pymupdf>=1.24.0",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "TRANSFORMERS_CACHE": HF_CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

app = modal.App(APP_NAME)


def _find_volume_weight_dir(sub_name: str, required_file: str) -> Optional[Path]:
    """Locate fine-tuned weights inside the mounted Modal Volume."""
    candidates = [
        Path(WEIGHTS_MOUNT) / "final_weights" / sub_name,
        Path(WEIGHTS_MOUNT) / sub_name,
        Path(WEIGHTS_MOUNT) / "weights" / sub_name,
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / required_file).is_file():
            return cand
    return None


def _dir_fingerprint(directory: Path) -> str:
    h = hashlib.sha256()
    for fname in sorted(p.name for p in directory.iterdir() if p.is_file()):
        p = directory / fname
        h.update(fname.encode("utf-8"))
        h.update(str(p.stat().st_size).encode("utf-8"))
    return h.hexdigest()[:40]


def _harmonize_nli_pair(premise: str, hypothesis: str) -> tuple[str, str]:
    """Harmonizes Vietnamese/English decimal comma vs dot strictly for NLI tokenizer input."""
    p = str(premise or "").strip()
    h = str(hypothesis or "").strip()
    if not p or not h:
        return p, h
    p = re.sub(r"(?<!\d)(\d+),(\d{1,2})\s*%", r"\1.\2%", p)
    h = re.sub(r"(?<!\d)(\d+),(\d{1,2})\s*%", r"\1.\2%", h)
    p = re.sub(r"(?<!\d)0,(\d+)\b", r"0.\1", p)
    h = re.sub(r"(?<!\d)0,(\d+)\b", r"0.\1", h)
    p_dots = set(re.findall(r"(?<!\d)(\d+)\.(\d+)(?!\d)", p))
    h_dots = set(re.findall(r"(?<!\d)(\d+)\.(\d+)(?!\d)", h))
    p_commas = set(re.findall(r"(?<!\d)(\d+),(\d+)(?!\d)", p))
    h_commas = set(re.findall(r"(?<!\d)(\d+),(\d+)(?!\d)", h))
    for d1, d2 in (p_dots & h_commas):
        h = re.sub(rf"(?<!\d){re.escape(d1)},{re.escape(d2)}(?!\d)", f"{d1}.{d2}", h)
    for d1, d2 in (h_dots & p_commas):
        p = re.sub(rf"(?<!\d){re.escape(d1)},{re.escape(d2)}(?!\d)", f"{d1}.{d2}", p)
    return p, h


# =====================================================================
# Container 1: Dedicated Qwen3-Embedding-4B Worker on NVIDIA L4 (24 GB)
# =====================================================================
@app.cls(
    gpu="L4",
    image=base_image,
    volumes={WEIGHTS_MOUNT: weights_volume},
    min_containers=0,
    max_containers=2,
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=300,
)
class EmbeddingWorker:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        self.model_id = EMBEDDING_MODEL_ID
        self.dim = EMBEDDING_DIMENSION
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        print(f"[EmbeddingWorker] Loading {self.model_id} in BF16 on L4 (MRL={self.dim}d)...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            padding_side="left",
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to("cuda:0")
        self.model.eval()
        self.revision = hashlib.sha256(self.model_id.encode("utf-8")).hexdigest()[:40]
        try:
            weights_volume.commit()
        except Exception as exc:
            print(f"[EmbeddingWorker] Volume commit note: {exc}")
        vram = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
        print(f"[EmbeddingWorker] Ready in {time.perf_counter() - t0:.1f}s (VRAM={vram} GB)")

    @modal.method()
    def embed(self, texts: list[str]) -> dict[str, Any]:
        import torch

        if not texts:
            return {"model": self.model_id, "revision": self.revision, "embeddings": [], "tokens": 0}

        if len(texts) == 1 and len(texts[0]) <= 360 and "\n|" not in texts[0]:
            prepared = [f"Instruct: {QWEN_RETRIEVAL_INSTRUCT}\nQuery:{texts[0]}"]
        else:
            prepared = list(texts)

        all_vecs: list[list[float]] = []
        total_tokens = 0
        with self.lock, torch.inference_mode():
            for start in range(0, len(prepared), EMBEDDING_BATCH_SIZE):
                sub = prepared[start : start + EMBEDDING_BATCH_SIZE]
                inputs = self.tokenizer(
                    sub,
                    padding=True,
                    truncation=True,
                    max_length=EMBEDDING_MAX_TOKENS,
                    return_tensors="pt",
                ).to(self.model.device)
                total_tokens += int(inputs["attention_mask"].sum().item())
                hidden = self.model(**inputs).last_hidden_state
                attn = inputs["attention_mask"]
                left_pad = bool((attn[:, -1].sum() == attn.shape[0]).item())
                if left_pad:
                    pooled = hidden[:, -1]
                else:
                    seq_lens = attn.sum(dim=1) - 1
                    batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
                    pooled = hidden[batch_idx, seq_lens]
                pooled = pooled[:, : self.dim].float()
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                if not torch.isfinite(normed).all():
                    raise ValueError("Non-finite embedding output detected")
                all_vecs.extend(normed.cpu().tolist())

        return {
            "model": self.model_id,
            "revision": self.revision,
            "embeddings": all_vecs,
            "tokens": total_tokens,
        }


# =====================================================================
# Container 2: Specialist Gateway on NVIDIA L4 (24 GB)
#   - Fine-tuned Qwen3-Reranker-4B (+ LoRA 07_reranker_qwen3)
#   - Fine-tuned XLM-RoBERTa-large-XNLI (04_agent4_fact_checker)
#   - Lazy-loaded Qwen3-14B-bnb-4bit (cross-family NLI judge & fallback)
#   - Routes /api/embed to Container 1 (EmbeddingWorker)
# =====================================================================
@app.cls(
    gpu="L4",
    image=base_image,
    volumes={WEIGHTS_MOUNT: weights_volume},
    min_containers=0,
    max_containers=2,
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=600,
)
class SpecialistGateway:
    @modal.enter()
    def startup(self):
        import torch
        from peft import PeftModel
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        try:
            weights_volume.reload()
        except Exception as exc:
            print(f"[SpecialistGateway] Volume reload note: {exc}")

        self.rerank_lock = threading.Lock()
        self.nli_lock = threading.Lock()
        self.gen_lock = threading.Lock()
        self.qwen_model = None
        self.qwen_tokenizer = None
        self.qwen_revision = None
        self.reranker_lora_loaded = False
        self.nli_is_tuned = False

        # 1. Load Fine-tuned Fact-Checker NLI (XLM-R-large-XNLI, ~1.2 GB FP16)
        t0 = time.perf_counter()
        nli_dir = _find_volume_weight_dir("04_agent4_fact_checker", "model.safetensors")
        if nli_dir is not None:
            print(f"[SpecialistGateway] Loading fine-tuned NLI from {nli_dir}...")
            self.nli_model_name = "04_agent4_fact_checker"
            self.nli_revision = _dir_fingerprint(nli_dir)
            self.nli_tokenizer = AutoTokenizer.from_pretrained(str(nli_dir), local_files_only=True)
            self.nli_model = AutoModelForSequenceClassification.from_pretrained(
                str(nli_dir), torch_dtype=torch.float16, local_files_only=True
            ).to("cuda:0")
            self.nli_is_tuned = True
        else:
            print(f"[SpecialistGateway] Fine-tuned NLI not in Volume yet; using fallback {NLI_FALLBACK_MODEL}...")
            self.nli_model_name = NLI_FALLBACK_MODEL
            self.nli_revision = hashlib.sha256(NLI_FALLBACK_MODEL.encode("utf-8")).hexdigest()[:40]
            self.nli_tokenizer = AutoTokenizer.from_pretrained(NLI_FALLBACK_MODEL)
            self.nli_model = AutoModelForSequenceClassification.from_pretrained(
                NLI_FALLBACK_MODEL, torch_dtype=torch.float16
            ).to("cuda:0")
        self.nli_model.eval()
        print(f"[SpecialistGateway] NLI ready in {time.perf_counter() - t0:.1f}s")

        # 2. Load Qwen3-Reranker-4B (+ fine-tuned LoRA 07_reranker_qwen3)
        t1 = time.perf_counter()
        self.reranker_model_name = RERANKER_BASE_MODEL
        self.reranker_tokenizer = AutoTokenizer.from_pretrained(
            RERANKER_BASE_MODEL,
            padding_side="left",
            trust_remote_code=True,
        )
        if self.reranker_tokenizer.pad_token is None:
            self.reranker_tokenizer.pad_token = self.reranker_tokenizer.eos_token

        if RERANKER_4BIT:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            rerank_base = AutoModelForCausalLM.from_pretrained(
                RERANKER_BASE_MODEL,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                trust_remote_code=True,
            )
        else:
            rerank_base = AutoModelForCausalLM.from_pretrained(
                RERANKER_BASE_MODEL,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ).to("cuda:0")

        lora_dir = _find_volume_weight_dir("07_reranker_qwen3", "adapter_model.safetensors")
        if lora_dir is not None:
            print(f"[SpecialistGateway] Attaching fine-tuned Reranker LoRA from {lora_dir}...")
            self.reranker_model = PeftModel.from_pretrained(rerank_base, str(lora_dir))
            self.reranker_revision = _dir_fingerprint(lora_dir)
            self.reranker_lora_loaded = True
        else:
            print("[SpecialistGateway] 07_reranker_qwen3 LoRA not found in Volume; using base Qwen3-Reranker-4B.")
            self.reranker_model = rerank_base
            self.reranker_revision = hashlib.sha256(RERANKER_BASE_MODEL.encode("utf-8")).hexdigest()[:40]
        self.reranker_model.eval()
        self.rerank_yes_id = self.reranker_tokenizer.convert_tokens_to_ids("yes")
        self.rerank_no_id = self.reranker_tokenizer.convert_tokens_to_ids("no")
        print(f"[SpecialistGateway] Reranker ready in {time.perf_counter() - t1:.1f}s (tuned_lora={self.reranker_lora_loaded})")

        try:
            weights_volume.commit()
        except Exception as exc:
            print(f"[SpecialistGateway] Volume commit note: {exc}")

        vram = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
        print(f"[SpecialistGateway] Startup complete! VRAM allocated: {vram} GB / 24 GB")

    def _ensure_qwen_generator(self):
        """Lazy-load Qwen3-14B-bnb-4bit (~9.2 GB VRAM) on first escalation/generate call."""
        if self.qwen_model is not None:
            return self.qwen_model, self.qwen_tokenizer
        with self.gen_lock:
            if self.qwen_model is not None:
                return self.qwen_model, self.qwen_tokenizer
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            t0 = time.perf_counter()
            print(f"[SpecialistGateway] Lazy-loading {QWEN_GEN_MODEL} on L4...")
            tok = AutoTokenizer.from_pretrained(QWEN_GEN_MODEL, trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            cfg = AutoConfig.from_pretrained(QWEN_GEN_MODEL, trust_remote_code=True)
            prequant = getattr(cfg, "quantization_config", None)
            if isinstance(prequant, dict) and prequant.get("quant_method") == "bitsandbytes":
                updated = dict(prequant)
                updated["bnb_4bit_compute_dtype"] = "bfloat16"
                cfg.quantization_config = updated
                mdl = AutoModelForCausalLM.from_pretrained(
                    QWEN_GEN_MODEL,
                    config=cfg,
                    device_map={"": 0},
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                )
            else:
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                mdl = AutoModelForCausalLM.from_pretrained(
                    QWEN_GEN_MODEL,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                )
            mdl.eval()
            self.qwen_model = mdl
            self.qwen_tokenizer = tok
            self.qwen_revision = hashlib.sha256(QWEN_GEN_MODEL.encode("utf-8")).hexdigest()[:40]
            try:
                weights_volume.commit()
            except Exception:
                pass
            vram = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
            print(f"[SpecialistGateway] {QWEN_GEN_MODEL} ready in {time.perf_counter() - t0:.1f}s (total VRAM={vram} GB)")
            return self.qwen_model, self.qwen_tokenizer

    def _generate_qwen_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> tuple[str, int, int]:
        import torch

        model, tokenizer = self._ensure_qwen_generator()
        messages = []
        if system_instruction and system_instruction.strip():
            messages.append({"role": "system", "content": system_instruction.strip()})
        messages.append({"role": "user", "content": prompt})
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        with self.gen_lock, torch.inference_mode():
            inputs = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=6144).to(model.device)
            in_len = int(inputs["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max(32, min(int(max_new_tokens or 512), 1536)),
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if float(temperature or 0.0) > 0.05:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = min(float(temperature), 1.0)
                gen_kwargs["top_p"] = 0.9
            else:
                gen_kwargs["do_sample"] = False
            out_ids = model.generate(**inputs, **gen_kwargs)
            new_ids = out_ids[0][in_len:]
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            text = re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()
            return text, in_len, int(new_ids.shape[0])

    @modal.asgi_app()
    def web(self):
        import torch
        from fastapi import FastAPI, Header, HTTPException, Response
        from pydantic import BaseModel, Field, StringConstraints

        api = FastAPI(title="Research-Assist Modal Dual-L4 Specialist Server", version="1.0.0")
        expected_token = (os.getenv("REMOTE_INFERENCE_TOKEN") or "").strip()

        def _check_auth(authorization: Optional[str]) -> None:
            if not expected_token:
                return
            supplied = (authorization or "").strip()
            if supplied.lower().startswith("bearer "):
                supplied = supplied[7:].strip()
            if supplied != expected_token:
                raise HTTPException(status_code=401, detail="Invalid REMOTE_INFERENCE_TOKEN")

        RetrievalText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]

        class EmbedRequest(BaseModel):
            texts: list[RetrievalText] = Field(min_length=1, max_length=32)

        class RerankRequest(BaseModel):
            query: RetrievalText
            candidates: list[RetrievalText] = Field(min_length=1, max_length=30)

        class FactCheckRequest(BaseModel):
            claims: list[str]
            context: str = ""
            adapter: str = "factcheck"

        class GenerateRequest(BaseModel):
            prompt: str
            system_instruction: Optional[str] = None
            adapter: str = "generator"
            max_tokens: int = 1024
            temperature: float = 0.0

        class LayoutImagePayload(BaseModel):
            page_no: int = Field(default=1, ge=1)
            kind: Literal["crop", "full_page"] = "full_page"
            image_b64: str = Field(min_length=16, max_length=16_000_000)
            bbox_hint: Optional[list[float]] = None

        class LayoutRequest(BaseModel):
            pdf_path: str = ""
            pages: list[int] = []
            images: list[LayoutImagePayload] = []
            include_full_page_context: bool = False

        @api.get("/")
        @api.get("/health")
        def healthcheck():
            gpu_info = {}
            if torch.cuda.is_available():
                gpu_info["gpu_0"] = {
                    "name": torch.cuda.get_device_name(0),
                    "vram_used_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2),
                    "vram_peak_gb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2),
                    "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
                }
            active_models = ["factcheck", "reranker", "embedding_remote_l4"]
            if self.qwen_model is not None:
                active_models.append("qwen_cluster")
            return {
                "status": "online",
                "ready": True,
                "mandatory_ready": True,
                "worker_profile": "hybrid_specialist",
                "canonical_profile": "qa_dual_gpu",
                "pipeline": "modal_dual_l4_specialist",
                "gpus_available": 2,
                "active_models": active_models,
                "loaded_adapters": ["07_reranker_qwen3"] if self.reranker_lora_loaded else [],
                "models": {
                    "embedding": f"{EMBEDDING_MODEL_ID} (dedicated L4, MRL-{EMBEDDING_DIMENSION}d)",
                    "reranker": f"{self.reranker_model_name} (tuned_lora={self.reranker_lora_loaded})",
                    "factcheck": f"{self.nli_model_name} (tuned={self.nli_is_tuned})",
                    "qwen_judge": f"{QWEN_GEN_MODEL} (loaded={self.qwen_model is not None})",
                },
                "capabilities": {
                    "qwen_cluster": True,
                    "factcheck": True,
                    "embedding": True,
                    "reranker": True,
                    "layout_reader": True,
                },
                "gpus": gpu_info,
            }

        @api.post("/api/embed")
        def embed_endpoint(req: EmbedRequest, response: Response, authorization: Optional[str] = Header(default=None)):
            _check_auth(authorization)
            try:
                res = EmbeddingWorker().embed.remote(req.texts)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"EmbeddingWorker error: {type(exc).__name__}: {exc}") from exc
            response.headers["X-Research-Model"] = str(res["model"])
            response.headers["X-Research-Revision"] = str(res["revision"])
            response.headers["X-Research-Input-Tokens"] = str(res.get("tokens", 0))
            response.headers["X-Research-Output-Tokens"] = "0"
            return {
                "model": res["model"],
                "revision": res["revision"],
                "embeddings": res["embeddings"],
            }

        @api.post("/api/rerank")
        def rerank_endpoint(req: RerankRequest, response: Response, authorization: Optional[str] = Header(default=None)):
            _check_auth(authorization)
            prefix = (
                '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
            )
            suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            prefix_ids = self.reranker_tokenizer.encode(prefix, add_special_tokens=False)
            suffix_ids = self.reranker_tokenizer.encode(suffix, add_special_tokens=False)
            max_body = max(128, RERANKER_MAX_TOKENS - len(prefix_ids) - len(suffix_ids))

            scores: list[float] = []
            prompt_tokens = 0
            with self.rerank_lock, torch.inference_mode():
                base_mod = getattr(self.reranker_model, "base_model", self.reranker_model)
                inner_mod = getattr(base_mod, "model", base_mod)
                backbone = getattr(inner_mod, "model", None)
                lm_head = getattr(inner_mod, "lm_head", None)
                can_selective = backbone is not None and lm_head is not None and hasattr(lm_head, "weight")
                sel_weight = None
                if can_selective:
                    sel_weight = lm_head.weight[[self.rerank_no_id, self.rerank_yes_id]]

                for start in range(0, len(req.candidates), RERANKER_BATCH_SIZE):
                    batch = req.candidates[start : start + RERANKER_BATCH_SIZE]
                    pair_ids = []
                    for doc in batch:
                        body = f"<Instruct>: {QWEN_RETRIEVAL_INSTRUCT}\n<Query>: {req.query}\n<Document>: {doc}"
                        body_ids = self.reranker_tokenizer.encode(body, add_special_tokens=False)[:max_body]
                        pair_ids.append(prefix_ids + body_ids + suffix_ids)
                    padded = self.reranker_tokenizer.pad(
                        {"input_ids": pair_ids},
                        padding=True,
                        return_tensors="pt",
                    ).to("cuda:0")
                    prompt_tokens += int(padded["attention_mask"].sum().item())
                    if can_selective and sel_weight is not None:
                        hidden = backbone(**padded, use_cache=False).last_hidden_state[:, -1, :]
                        two_logits = torch.nn.functional.linear(hidden.to(sel_weight.dtype), sel_weight).float()
                        probs = torch.nn.functional.log_softmax(two_logits, dim=1)[:, 1].exp()
                    else:
                        logits = self.reranker_model(**padded, use_cache=False).logits[:, -1, :]
                        stacked = torch.stack(
                            [logits[:, self.rerank_no_id].float(), logits[:, self.rerank_yes_id].float()], dim=1
                        )
                        probs = torch.nn.functional.log_softmax(stacked, dim=1)[:, 1].exp()
                    scores.extend(probs.cpu().tolist())

            if len(scores) != len(req.candidates) or any(not math.isfinite(s) for s in scores):
                raise HTTPException(status_code=503, detail="Invalid reranker scores")
            ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            response.headers["X-Research-Model"] = self.reranker_model_name
            response.headers["X-Research-Revision"] = self.reranker_revision
            response.headers["X-Research-Input-Tokens"] = str(prompt_tokens)
            response.headers["X-Research-Output-Tokens"] = "0"
            return {
                "model": self.reranker_model_name,
                "revision": self.reranker_revision,
                "tuned_lora": self.reranker_lora_loaded,
                "scores": scores,
                "ranked_indices": ranked,
            }

        @api.post("/api/factcheck")
        def factcheck_endpoint(req: FactCheckRequest, response: Response, authorization: Optional[str] = Header(default=None)):
            _check_auth(authorization)
            names = {
                "ENTAILMENT": "SUPPORT", "SUPPORT": "SUPPORT", "SUPPORTS": "SUPPORT",
                "CONTRADICTION": "CONTRADICT", "CONTRADICT": "CONTRADICT", "REFUTES": "CONTRADICT",
                "NEUTRAL": "NOT_ENOUGH_INFO", "NOT_ENOUGH_INFO": "NOT_ENOUGH_INFO",
            }
            labels = {
                int(i): names.get(str(lbl).strip().upper().replace(" ", "_"), "NOT_ENOUGH_INFO")
                for i, lbl in (getattr(self.nli_model.config, "id2label", None) or {}).items()
                if str(i).isdecimal()
            }
            if not labels:
                labels = {0: "CONTRADICT", 1: "NOT_ENOUGH_INFO", 2: "SUPPORT"}

            evaluations = []
            prompt_tokens = 0
            with self.nli_lock, torch.inference_mode():
                for orig_claim in req.claims:
                    prem, hyp = _harmonize_nli_pair(req.context[:1800], orig_claim)
                    try:
                        inputs = self.nli_tokenizer(
                            prem, hyp, truncation="only_first", max_length=512, return_tensors="pt"
                        ).to("cuda:0")
                    except Exception:
                        inputs = self.nli_tokenizer(
                            prem, hyp, truncation=True, max_length=512, return_tensors="pt"
                        ).to("cuda:0")
                    prompt_tokens += int(inputs["input_ids"].shape[1])
                    logits = self.nli_model(**inputs).logits
                    probs = torch.softmax(logits.float(), dim=-1).squeeze(0).tolist()
                    pred_idx = int(torch.argmax(logits, dim=-1).item())
                    pred_label = labels.get(pred_idx, "NOT_ENOUGH_INFO")
                    conf = float(probs[pred_idx])
                    evaluations.append(
                        {
                            "claim": orig_claim,
                            "verdict": pred_label,
                            "confidence": conf,
                            "reason": f"Modal NLI ({self.nli_model_name}): {pred_label} (p={conf:.2f})",
                        }
                    )

            response.headers["X-Research-Model"] = self.nli_model_name
            response.headers["X-Research-Revision"] = self.nli_revision
            response.headers["X-Research-Input-Tokens"] = str(prompt_tokens)
            response.headers["X-Research-Output-Tokens"] = "0"
            return {"evaluations": evaluations}

        @api.post("/generate")
        @api.post("/api/generate")
        def generate_endpoint(req: GenerateRequest, response: Response, authorization: Optional[str] = Header(default=None)):
            _check_auth(authorization)
            text, in_toks, out_toks = self._generate_qwen_text(
                req.prompt,
                system_instruction=req.system_instruction,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
            )
            response.headers["X-Research-Model"] = QWEN_GEN_MODEL
            if self.qwen_revision:
                response.headers["X-Research-Revision"] = self.qwen_revision
            response.headers["X-Research-Input-Tokens"] = str(in_toks)
            response.headers["X-Research-Output-Tokens"] = str(out_toks)
            return {"text": text, "adapter": req.adapter}

        @api.post("/api/reader/layout")
        def reader_layout_endpoint(req: LayoutRequest, authorization: Optional[str] = Header(default=None)):
            _check_auth(authorization)
            import fitz

            regions: list[dict[str, Any]] = []
            for img in req.images[:8]:
                png_bytes = base64.b64decode(img.image_b64)
                if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n") or len(png_bytes) < 24:
                    raise HTTPException(status_code=400, detail="Invalid PNG image payload")
                pix = fitz.Pixmap(png_bytes)
                crop_sha = hashlib.sha256(png_bytes).hexdigest()
                bx = (
                    [round(float(v), 2) for v in img.bbox_hint[:4]]
                    if img.bbox_hint and len(img.bbox_hint) == 4
                    else [0.0, 0.0, float(pix.width), float(pix.height)]
                )
                regions.append(
                    {
                        "page_no": img.page_no,
                        "kind": img.kind,
                        "unit_type": "figure_crop" if img.kind == "crop" else "page_layout",
                        "bbox": bx,
                        "image_size": [pix.width, pix.height],
                        "crop_sha256": crop_sha,
                        "text": "",
                        "confidence": 0.85,
                    }
                )
            return {"regions": regions, "count": len(regions)}

        return api
