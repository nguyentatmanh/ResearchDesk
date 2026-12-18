"""
Modal.com Serverless Triple-L4 Max-Accuracy Inference Server for Research-Assist (Multi-Agent RAG).

Architecture (3 independent NVIDIA L4 24GB containers, ALL scale-to-zero min_containers=0):
  - Container 1 (`EmbeddingWorker` on L4 24GB):
      * `Qwen/Qwen3-Embedding-8B` (BF16 + SDPA, ~15.2 GB VRAM, native 4096d, instruction-aware query prefix)
  - Container 2 (`SpecialistGateway` on L4 24GB, single public HTTPS ASGI entrypoint):
      * `GET  /health`           -> live telemetry & capability contract
      * `POST /api/embed`        -> dispatches to Container 1 (`EmbeddingWorker`)
      * `POST /api/rerank`       -> `Qwen/Qwen3-Reranker-4B` (BF16 + SDPA + LoRA `07_reranker_qwen3`, selective yes/no head)
      * `POST /api/factcheck`    -> fine-tuned `XLM-RoBERTa-large-XNLI` (`04_agent4_fact_checker`, FP16 + decimal harmonization)
      * `POST /api/generate` & specialist aliases -> dispatches to Container 3 (`ReasoningWorker`)
      * `POST /api/reader/layout`-> lightweight PyMuPDF foreground region detector
  - Container 3 (`ReasoningWorker` on L4 24GB, wakes ONLY on fallback / NLI judge / gpu_finetune):
      * `unsloth/Qwen3-32B-bnb-4bit` (~19.5 GB VRAM, SDPA + BF16 compute, sleeps at $0 during Gemini runs)

Deploy:
    python -m modal deploy modal_deploy/modal_server.py
"""

from __future__ import annotations

import base64
import hashlib
import json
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
SECRET_NAME = os.getenv("MODAL_SECRET_NAME", "research-assist-secrets")
WEIGHTS_MOUNT = "/weights"
HF_CACHE_DIR = f"{WEIGHTS_MOUNT}/hf_cache"
REGISTRY_LOCAL_PATH = Path(__file__).resolve().parent / "model_registry.json"
REGISTRY_REMOTE_PATH = "/app/model_registry.json"

EMBEDDING_MODEL_ID = os.getenv("MODAL_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B")
EMBEDDING_DIMENSION = int(os.getenv("MODAL_EMBEDDING_DIMENSION", "4096"))
EMBEDDING_MAX_TOKENS = int(os.getenv("MODAL_EMBEDDING_MAX_TOKENS", "1024"))
EMBEDDING_BATCH_SIZE = int(os.getenv("MODAL_EMBEDDING_BATCH_SIZE", "6"))

RERANKER_BASE_MODEL = os.getenv("MODAL_RERANKER_MODEL", "Qwen/Qwen3-Reranker-4B")
RERANKER_4BIT = os.getenv("MODAL_RERANKER_4BIT", "false").strip().lower() in ("1", "true", "yes")
RERANKER_MAX_TOKENS = int(os.getenv("MODAL_RERANKER_MAX_TOKENS", "512"))
RERANKER_BATCH_SIZE = int(os.getenv("MODAL_RERANKER_BATCH_SIZE", "4"))

NLI_FALLBACK_MODEL = os.getenv(
    "MODAL_NLI_FALLBACK_MODEL",
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
)

QWEN_GEN_MODEL = os.getenv("MODAL_QWEN_GEN_MODEL", "unsloth/Qwen3-32B-bnb-4bit")
QWEN_MAX_INPUT_TOKENS = int(os.getenv("MODAL_QWEN_MAX_INPUT_TOKENS", "4096"))
SCALEDOWN_SECONDS = int(os.getenv("MODAL_SCALEDOWN_SECONDS", "180"))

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
if REGISTRY_LOCAL_PATH.is_file():
    base_image = base_image.add_local_file(str(REGISTRY_LOCAL_PATH), remote_path=REGISTRY_REMOTE_PATH)

app = modal.App(APP_NAME)


def _load_registry_metadata() -> dict[str, Any]:
    for cand in (Path(REGISTRY_REMOTE_PATH), REGISTRY_LOCAL_PATH):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {"registry_version": "unknown", "models": {}}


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
# Container 1: Dedicated Qwen3-Embedding-8B Worker on NVIDIA L4 (24 GB)
# =====================================================================
@app.cls(
    gpu="L4",
    image=base_image,
    volumes={WEIGHTS_MOUNT: weights_volume},
    min_containers=0,
    max_containers=1,
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=300,
)
class EmbeddingWorker:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        self.model_id = os.getenv("MODAL_EMBEDDING_MODEL", EMBEDDING_MODEL_ID)
        self.dim = int(os.getenv("MODAL_EMBEDDING_DIMENSION", str(EMBEDDING_DIMENSION)))
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        print(f"[EmbeddingWorker] Loading {self.model_id} in BF16+SDPA on L4 (MRL={self.dim}d)...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            padding_side="left",
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        try:
            self.model = AutoModel.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=True,
            ).to("cuda:0")
        except Exception:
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
                hidden = self.model(**inputs, use_cache=False).last_hidden_state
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
# Container 3: Dedicated Qwen3-32B Reasoning & Fallback Worker (L4 24 GB)
#   - Sleeps at $0 during normal Gemini runs; wakes ONLY for NLI judge /
#     gpu_finetune / Gemini quota fallback.
# =====================================================================
@app.cls(
    gpu="L4",
    image=base_image,
    volumes={WEIGHTS_MOUNT: weights_volume},
    min_containers=0,
    max_containers=1,
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=600,
)
class ReasoningWorker:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        try:
            weights_volume.reload()
        except Exception as exc:
            print(f"[ReasoningWorker] Volume reload note: {exc}")

        self.model_id = os.getenv("MODAL_QWEN_GEN_MODEL", QWEN_GEN_MODEL)
        self.max_input_tokens = int(os.getenv("MODAL_QWEN_MAX_INPUT_TOKENS", str(QWEN_MAX_INPUT_TOKENS)))
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        print(f"[ReasoningWorker] Loading {self.model_id} on dedicated L4 (24 GB)...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        cfg = AutoConfig.from_pretrained(self.model_id, trust_remote_code=True)
        prequant = getattr(cfg, "quantization_config", None)
        if isinstance(prequant, dict) and prequant.get("quant_method") == "bitsandbytes":
            updated = dict(prequant)
            updated["bnb_4bit_compute_dtype"] = "bfloat16"
            cfg.quantization_config = updated
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                config=cfg,
                attn_implementation="sdpa",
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
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                quantization_config=bnb_cfg,
                attn_implementation="sdpa",
                device_map={"": 0},
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
        self.model.eval()
        self.revision = hashlib.sha256(self.model_id.encode("utf-8")).hexdigest()[:40]
        try:
            weights_volume.commit()
        except Exception as exc:
            print(f"[ReasoningWorker] Volume commit note: {exc}")
        vram = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
        print(f"[ReasoningWorker] {self.model_id} ready in {time.perf_counter() - t0:.1f}s (VRAM={vram} GB / 24 GB)")

    @modal.method()
    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        import torch

        clean_prompt = str(prompt or "")
        use_thinking = bool(enable_thinking)
        if clean_prompt.startswith("/think\n") or clean_prompt.startswith("/think "):
            use_thinking = True
            clean_prompt = clean_prompt[6:].lstrip()
        elif clean_prompt.startswith("/no_think\n") or clean_prompt.startswith("/no_think "):
            use_thinking = False
            clean_prompt = clean_prompt[9:].lstrip()

        messages = []
        if system_instruction and system_instruction.strip():
            messages.append({"role": "system", "content": system_instruction.strip()})
        messages.append({"role": "user", "content": clean_prompt})
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=use_thinking,
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        with self.lock, torch.inference_mode():
            inputs = self.tokenizer(
                rendered,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens,
            ).to(self.model.device)
            in_len = int(inputs["input_ids"].shape[1])
            cap_limit = 2048 if use_thinking else 1536
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max(32, min(int(max_new_tokens or 512), cap_limit)),
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if float(temperature or 0.0) > 0.05:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = min(float(temperature), 1.0)
                gen_kwargs["top_p"] = 0.9
            else:
                gen_kwargs["do_sample"] = False
            out_ids = self.model.generate(**inputs, **gen_kwargs)
            new_ids = out_ids[0][in_len:]
            out_len = int(new_ids.shape[0])
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            text = re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()
            del inputs, out_ids, new_ids
            if in_len > 2048:
                torch.cuda.empty_cache()

        return {
            "text": text,
            "in_tokens": in_len,
            "out_tokens": out_len,
            "model": self.model_id,
            "revision": self.revision,
        }


# =====================================================================
# Container 2: Specialist Gateway on NVIDIA L4 (24 GB)
#   - Fine-tuned Qwen3-Reranker-4B (BF16 + SDPA + LoRA 07_reranker_qwen3)
#   - Fine-tuned XLM-RoBERTa-large-XNLI (04_agent4_fact_checker, FP16)
#   - Routes /api/embed    -> Container 1 (EmbeddingWorker, Qwen3-Embedding-8B)
#   - Routes /api/generate -> Container 3 (ReasoningWorker, Qwen3-32B-bnb-4bit)
# =====================================================================
@app.cls(
    gpu="L4",
    image=base_image,
    volumes={WEIGHTS_MOUNT: weights_volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    min_containers=0,
    max_containers=1,
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=600,
)
@modal.concurrent(max_inputs=8)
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
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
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
        self.reranker_4bit = os.getenv(
            "MODAL_RERANKER_4BIT", "true" if RERANKER_4BIT else "false"
        ).strip().lower() in ("1", "true", "yes", "on")
        self.reranker_model_name = RERANKER_BASE_MODEL
        self.reranker_tokenizer = AutoTokenizer.from_pretrained(
            RERANKER_BASE_MODEL,
            padding_side="left",
            trust_remote_code=True,
        )
        if self.reranker_tokenizer.pad_token is None:
            self.reranker_tokenizer.pad_token = self.reranker_tokenizer.eos_token

        if self.reranker_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            rerank_base = AutoModelForCausalLM.from_pretrained(
                RERANKER_BASE_MODEL,
                quantization_config=bnb_cfg,
                attn_implementation="sdpa",
                device_map={"": 0},
                trust_remote_code=True,
            )
        else:
            rerank_base = AutoModelForCausalLM.from_pretrained(
                RERANKER_BASE_MODEL,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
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

    def _generate_qwen_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> tuple[str, int, int, str, str]:
        """Dispatch LLM generation / NLI escalation to dedicated Container 3 (ReasoningWorker: Qwen3-32B)."""
        res = ReasoningWorker().generate.remote(
            prompt=prompt,
            system_instruction=system_instruction,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )
        return (
            str(res.get("text") or ""),
            int(res.get("in_tokens", 0)),
            int(res.get("out_tokens", 0)),
            str(res.get("model") or QWEN_GEN_MODEL),
            str(res.get("revision") or ""),
        )

    @modal.asgi_app()
    def web(self):
        import torch
        from fastapi import FastAPI, Header, HTTPException, Response
        from pydantic import BaseModel, Field, StringConstraints

        api = FastAPI(title="Research-Assist Modal Triple-L4 Specialist Server", version="2.0.0")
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
            enable_thinking: bool = False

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
            active_models = ["factcheck", "reranker", "embedding_remote_l4", "qwen_cluster"]
            registry = _load_registry_metadata()
            return {
                "status": "online",
                "ready": True,
                "mandatory_ready": True,
                "worker_profile": "hybrid_specialist",
                "canonical_profile": "qa_dual_gpu",
                "pipeline": "modal_triple_l4_specialist",
                "registry_version": registry.get("registry_version", "unknown"),
                "gpus_available": 3,
                "active_models": active_models,
                "loaded_adapters": ["07_reranker_qwen3"] if self.reranker_lora_loaded else [],
                "models": {
                    "embedding": f"{EMBEDDING_MODEL_ID} (dedicated L4, native-{EMBEDDING_DIMENSION}d BF16+SDPA)",
                    "reranker": f"{self.reranker_model_name} (4bit={getattr(self, 'reranker_4bit', RERANKER_4BIT)}, tuned_lora={self.reranker_lora_loaded})",
                    "factcheck": f"{self.nli_model_name} (tuned={self.nli_is_tuned})",
                    "qwen_judge": f"{QWEN_GEN_MODEL} (dedicated L4, scale-to-zero)",
                },
                "registry_models": registry.get("models", {}),
                "capabilities": {
                    "qwen_cluster": True,
                    "router": True,
                    "generator": True,
                    "critic": True,
                    "writer": True,
                    "factcheck": True,
                    "embedding": True,
                    "reranker": True,
                    "layout_reader": False,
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
                    cand_weight = lm_head.weight[[self.rerank_no_id, self.rerank_yes_id]]
                    if getattr(cand_weight, "ndim", 0) == 2:
                        sel_weight = cand_weight
                    else:
                        can_selective = False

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
            try:
                text, in_toks, out_toks, model_id, rev = self._generate_qwen_text(
                    req.prompt,
                    system_instruction=req.system_instruction,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    enable_thinking=req.enable_thinking,
                )
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"ReasoningWorker error: {type(exc).__name__}: {exc}") from exc
            response.headers["X-Research-Model"] = model_id
            if rev:
                response.headers["X-Research-Revision"] = rev
            response.headers["X-Research-Input-Tokens"] = str(in_toks)
            response.headers["X-Research-Output-Tokens"] = str(out_toks)
            return {"text": text, "adapter": req.adapter, "model": model_id}

        def _parse_json_or_wrap(raw_text: str) -> dict[str, Any]:
            cleaned = (raw_text or "").strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
            m = re.search(r"\{[\s\S]*\}", cleaned)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    pass
            return {"text": raw_text}

        def _specialist_qwen_json(
            payload: dict[str, Any],
            *,
            role: str,
            default_system: str,
            response: Response,
            authorization: Optional[str],
        ) -> dict[str, Any]:
            _check_auth(authorization)
            prompt = str(payload.get("prompt") or "").strip()
            if not prompt:
                parts: list[str] = []
                if payload.get("query"):
                    parts.append(f"Question: {payload['query']}")
                if payload.get("language"):
                    parts.append(f"Answer language: {payload['language']}")
                if payload.get("feedback"):
                    parts.append(f"Feedback:\n{payload['feedback']}")
                if payload.get("draft_answer"):
                    parts.append(f"Draft answer:\n{payload['draft_answer']}")
                if payload.get("claims"):
                    parts.append(f"Claims:\n{json.dumps(payload['claims'], ensure_ascii=False)}")
                if payload.get("context"):
                    parts.append(f"Context:\n{payload['context']}")
                prompt = "\n\n".join(parts) if parts else json.dumps(payload, ensure_ascii=False)
            sys_inst = str(payload.get("system_instruction") or default_system).strip()
            max_toks = int(payload.get("max_tokens") or payload.get("max_new_tokens") or 768)
            temp = float(payload.get("temperature") or 0.0)
            enable_think = bool(payload.get("enable_thinking", False))
            try:
                text, in_toks, out_toks, model_id, rev = self._generate_qwen_text(
                    prompt,
                    system_instruction=sys_inst,
                    max_new_tokens=max_toks,
                    temperature=temp,
                    enable_thinking=enable_think,
                )
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"ReasoningWorker error: {type(exc).__name__}: {exc}") from exc
            response.headers["X-Research-Model"] = model_id
            if rev:
                response.headers["X-Research-Revision"] = rev
            response.headers["X-Research-Input-Tokens"] = str(in_toks)
            response.headers["X-Research-Output-Tokens"] = str(out_toks)
            parsed = _parse_json_or_wrap(text)
            parsed.setdefault("adapter", role)
            return parsed

        @api.post("/api/router")
        def router_alias_endpoint(payload: dict[str, Any], response: Response, authorization: Optional[str] = Header(default=None)):
            return _specialist_qwen_json(
                payload,
                role="router",
                default_system=(
                    "You are an academic query router. Return ONLY valid JSON with keys: "
                    "intent, complexity ('LOW'|'MEDIUM'|'HIGH'), sub_queries (list of strings), is_comparative_query (bool)."
                ),
                response=response,
                authorization=authorization,
            )

        @api.post("/api/summarize/generator")
        def summarize_generator_alias(payload: dict[str, Any], response: Response, authorization: Optional[str] = Header(default=None)):
            return _specialist_qwen_json(
                payload,
                role="generator",
                default_system=(
                    "You synthesize grounded scientific answers strictly from the provided source units. "
                    "Return ONLY valid JSON with keys: answer_status, answer, claims ([{text, unit_id}]), "
                    "evidence_spans ([{quote, unit_id}]). Copy verbatim quotes from the source units."
                ),
                response=response,
                authorization=authorization,
            )

        @api.post("/api/summarize/critic")
        def summarize_critic_alias(payload: dict[str, Any], response: Response, authorization: Optional[str] = Header(default=None)):
            return _specialist_qwen_json(
                payload,
                role="critic",
                default_system=(
                    "You critique draft scientific answers for strict factual grounding against provided context. "
                    "Return ONLY valid JSON with keys: action ('approve'|'rewrite'|'request_more_context'|'lower_confidence'), "
                    "feedback (string), unsupported_claims (list of strings)."
                ),
                response=response,
                authorization=authorization,
            )

        @api.post("/api/writer")
        def writer_alias_endpoint(payload: dict[str, Any], response: Response, authorization: Optional[str] = Header(default=None)):
            return _specialist_qwen_json(
                payload,
                role="writer",
                default_system=(
                    "You format verified scientific findings into a clear Markdown academic report with exact citations. "
                    "Never invent numbers or claims not present in the verified claims. Return ONLY valid JSON with key: report."
                ),
                response=response,
                authorization=authorization,
            )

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
