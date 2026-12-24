"""
Regression & Audit Verification Suite for ResearchDesk (PR-01 -> PR-09).
Covers Modal FastAPI schemas, Embedding dimension & single-flight contract,
Dense/Rerank fallback matrix, A3 Critic / A5 Writer protocols, RetrievalScope,
PDF false-fraction / suspect visual regions, capability negotiation, persistent
vector index, and per-agent memory isolation.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agents.agent1_retrieval.tools.remote_dense import (
    DenseRetrievalError,
    RemoteDenseRetriever,
)
from modal_deploy.modal_server import (
    _compute_model_revision,
    _prepare_embedding_inputs,
    build_specialist_fastapi_app,
)


class _MockGateway:
    """Lightweight CPU-only gateway stub matching SpecialistGateway's contract for FastAPI TestClient."""

    def __init__(self, *, embed_dim: int = 4096) -> None:
        self.embed_dim = embed_dim
        self.embed_model = "Qwen/Qwen3-Embedding-8B"
        self.embed_revision = "a" * 40
        self.reranker_model_name = "Qwen/Qwen3-Reranker-4B"
        self.reranker_revision = "b" * 40
        self.reranker_lora_loaded = True
        self.reranker_4bit = False
        self.nli_model_name = "04_agent4_fact_checker"
        self.nli_revision = "c" * 40
        self.nli_is_tuned = True
        self.embed_calls: list[tuple[list[str], str]] = []
        self.gen_calls: list[dict[str, Any]] = []
        self.nli_model = object()
        self.reranker_model = object()

    def _embed_remote(self, texts: list[str], input_type: str = "auto") -> dict[str, Any]:
        self.embed_calls.append((list(texts), input_type))
        vecs = [[1.0] + [0.0] * (self.embed_dim - 1) for _ in texts]
        return {
            "model": self.embed_model,
            "revision": self.embed_revision,
            "dimension": self.embed_dim,
            "embeddings": vecs,
            "tokens": sum(len(t.split()) for t in texts),
        }

    def _rerank_local(self, query: str, candidates: list[str]) -> tuple[list[float], int]:
        scores = [0.95 - 0.1 * i for i in range(len(candidates))]
        return scores, 42

    def _factcheck_local(self, context: str, claims: list[str]) -> tuple[list[dict[str, Any]], int]:
        evals = [
            {"claim": c, "verdict": "SUPPORT", "confidence": 0.96, "reason": "mock_nli"}
            for c in claims
        ]
        return evals, 36

    def _generate_qwen_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> tuple[str, int, int, str, str]:
        self.gen_calls.append(
            {
                "prompt": prompt,
                "system_instruction": system_instruction,
                "max_new_tokens": max_new_tokens,
            }
        )
        sys_l = (system_instruction or "").lower()
        if "claim_order" in sys_l:
            text = json.dumps({"claim_order": [1, 0]})
        elif "is_supported" in sys_l or "critique" in sys_l:
            text = json.dumps(
                {
                    "action": "approve",
                    "is_supported": True,
                    "confidence": 0.95,
                    "unsupported_claims": [],
                    "missing_key_points": [],
                    "issues_found": [],
                    "critique_rationale": "All claims are supported.",
                }
            )
        elif "router" in sys_l:
            text = json.dumps(
                {
                    "intent": "factual",
                    "complexity": "LOW",
                    "sub_queries": ["q1"],
                    "is_comparative_query": False,
                }
            )
        elif "synthesize" in sys_l:
            text = json.dumps(
                {
                    "answer_status": "ANSWERED",
                    "answer": "Grounded answer",
                    "claims": [{"text": "Grounded claim", "unit_id": "u1"}],
                    "evidence_spans": [{"quote": "Verbatim quote", "unit_id": "u1"}],
                }
            )
        elif "report" in sys_l:
            text = json.dumps({"report": "# Academic Report"})
        else:
            text = '{"status": "ok"}'
        return text, 25, 18, "unsloth/Qwen3-32B-bnb-4bit", "d" * 40


# =====================================================================
# PR-01: Modal FastAPI Schemas (no HTTP 422), Embedding Contract, CI
# =====================================================================


def test_pr01_modal_fastapi_all_endpoints_and_openapi_return_200(monkeypatch):
    monkeypatch.setenv("REMOTE_INFERENCE_TOKEN", "secret-modal-token")
    gw = _MockGateway(embed_dim=4096)
    app = build_specialist_fastapi_app(gw)
    client = TestClient(app)
    hdr = {"Authorization": "Bearer secret-modal-token"}

    # Public routes + OpenAPI schema must succeed cleanly on Python 3.11+
    assert client.get("/").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["worker_capabilities"]["supports_input_type"] is True

    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    for expected_path in ("/api/embed", "/api/rerank", "/api/factcheck", "/api/generate", "/generate"):
        assert expected_path in paths

    # Auth guard enforced on inference routes
    assert client.post("/api/embed", json={"texts": ["hello"]}).status_code == 401

    # /api/embed with explicit input_type & 4096d dimension
    emb_resp = client.post(
        "/api/embed",
        headers=hdr,
        json={"texts": ["Short passage."], "input_type": "passage"},
    )
    assert emb_resp.status_code == 200
    emb_body = emb_resp.json()
    assert emb_body["dimension"] == 4096
    assert len(emb_body["embeddings"][0]) == 4096
    assert emb_resp.headers["X-Research-Embedding-Dim"] == "4096"
    assert gw.embed_calls[-1] == (["Short passage."], "passage")

    # /api/rerank
    rr_resp = client.post(
        "/api/rerank",
        headers=hdr,
        json={"query": "What is accuracy?", "candidates": ["Acc is 95%.", "Unrelated."]},
    )
    assert rr_resp.status_code == 200
    assert rr_resp.json()["ranked_indices"] == [0, 1]

    # /api/factcheck
    fc_resp = client.post(
        "/api/factcheck",
        headers=hdr,
        json={"context": "Accuracy is 95.2%.", "claims": ["Accuracy is 95,2%."]},
    )
    assert fc_resp.status_code == 200
    assert fc_resp.json()["evaluations"][0]["verdict"] == "SUPPORT"

    # /generate (legacy route) and /api/generate
    for gen_path in ("/generate", "/api/generate"):
        g_resp = client.post(gen_path, headers=hdr, json={"prompt": "Say ok", "max_tokens": 32})
        assert g_resp.status_code == 200
        assert "text" in g_resp.json()

    # Specialist aliases
    for ep, payload in (
        ("/api/router", {"query": "Compare A and B"}),
        ("/api/summarize/generator", {"query": "Q", "context": "Ctx"}),
        ("/api/summarize/critic", {"query": "Q", "answer": "Draft", "context": "Ctx"}),
        ("/api/writer", {"query": "Q", "claims": [{"index": 0, "claim_text": "C"}]}),
    ):
        r = client.post(ep, headers=hdr, json=payload)
        assert r.status_code == 200, f"{ep} failed: {r.status_code} {r.text}"

    # /api/reader/layout with valid minimal 1x1 PNG
    import fitz

    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 2, 2), False)
    png_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
    lay_resp = client.post(
        "/api/reader/layout",
        headers=hdr,
        json={"images": [{"page_no": 1, "kind": "crop", "image_b64": png_b64}]},
    )
    assert lay_resp.status_code == 200
    assert lay_resp.json()["count"] == 1


def test_pr01_prepare_embedding_inputs_respects_explicit_input_type():
    short_passage = ["ResNet-18 achieves 95.2%."]
    assert _prepare_embedding_inputs(short_passage, "passage") == short_passage
    q_out = _prepare_embedding_inputs(short_passage, "query")
    assert q_out[0].startswith("Instruct: ") and "Query:ResNet-18 achieves 95.2%." in q_out[0]
    # Revision changes when dimension changes
    rev_1024 = _compute_model_revision("Qwen/Qwen3-Embedding-8B", extra="dim=1024")
    rev_4096 = _compute_model_revision("Qwen/Qwen3-Embedding-8B", extra="dim=4096")
    assert rev_1024 != rev_4096 and len(rev_4096) == 40


@pytest.mark.parametrize("dim", [1024, 2048, 4096])
def test_pr01_remote_dense_accepts_qwen3_dimensions_and_explicit_input_type(dim: int):
    retriever = RemoteDenseRetriever()
    seen_payloads: list[dict[str, Any]] = []
    rev = "e" * 40

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        texts = body["texts"]
        vecs = []
        for t in texts:
            if "Target" in t or "query" in t.lower():
                vecs.append([1.0, 0.0] + [0.0] * (dim - 2))
            else:
                vecs.append([0.0, 1.0] + [0.0] * (dim - 2))
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": rev,
                "dimension": dim,
                "embeddings": vecs,
            },
        )

    passages = [
        {"id": "p1", "text": "Background noise passage."},
        {"id": "p2", "text": "Target scientific result 98.4%."},
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ranked, got_rev = retriever.rank(
            "Find target query",
            passages,
            top_k=2,
            client=client,
            url="https://modal.invalid",
            model="Qwen/Qwen3-Embedding-8B",
            timeout=10.0,
        )

    assert got_rev == rev
    assert ranked[0]["id"] == "p2"
    assert seen_payloads[0]["input_type"] == "query"
    assert seen_payloads[1]["input_type"] == "passage"


def test_pr01_remote_dense_rejects_model_dim_mismatch_and_invalidates_cache_on_dim_change():
    retriever = RemoteDenseRetriever()
    rev = "f" * 40

    # 1. BGE-M3 must not accept 4096d
    def bad_bge_handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["texts"]
        return httpx.Response(
            200,
            json={
                "model": "BAAI/bge-m3",
                "revision": rev,
                "dimension": 4096,
                "embeddings": [[1.0] + [0.0] * 4095 for _ in texts],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(bad_bge_handler)) as client:
        with pytest.raises(DenseRetrievalError, match="invalid_embedding_response"):
            retriever.rank(
                "query",
                [{"id": "1", "text": "passage"}],
                top_k=1,
                client=client,
                url="https://bge.invalid",
                model="BAAI/bge-m3",
                timeout=10.0,
            )

    # 2. Query 4096d followed by passage 1024d must raise embedding_dimension_mismatch
    call_idx = {"n": 0}

    def drift_handler(request: httpx.Request) -> httpx.Response:
        call_idx["n"] += 1
        texts = json.loads(request.content)["texts"]
        d = 4096 if call_idx["n"] == 1 else 1024
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": rev,
                "dimension": d,
                "embeddings": [[1.0] + [0.0] * (d - 1) for _ in texts],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(drift_handler)) as client:
        with pytest.raises(DenseRetrievalError, match="embedding_dimension_mismatch"):
            retriever.rank(
                "query",
                [{"id": "1", "text": "passage"}],
                top_k=1,
                client=client,
                url="https://drift.invalid",
                model="Qwen/Qwen3-Embedding-8B",
                timeout=10.0,
            )

    # 3. Switching server from 1024d -> 4096d invalidates stale 1024d cache cleanly
    active_dim = {"d": 1024}
    passage_calls = {"n": 0}

    def switch_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("input_type") == "passage":
            passage_calls["n"] += 1
        d = active_dim["d"]
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": rev,
                "dimension": d,
                "embeddings": [[1.0] + [0.0] * (d - 1) for _ in body["texts"]],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(switch_handler)) as client:
        retriever.rank("q", [{"id": "1", "text": "cached text"}], top_k=1, client=client, url="https://sw.invalid", model="Qwen/Qwen3-Embedding-8B", timeout=10.0)
        assert passage_calls["n"] == 1
        active_dim["d"] = 4096
        retriever.rank("q", [{"id": "1", "text": "cached text"}], top_k=1, client=client, url="https://sw.invalid", model="Qwen/Qwen3-Embedding-8B", timeout=10.0)
        assert passage_calls["n"] == 2  # Cache invalidated cleanly on dimension switch


def test_pr01_remote_dense_releases_lock_during_http_and_cleans_inflight_on_error():
    retriever = RemoteDenseRetriever()
    rev = "1" * 40
    slow_started = threading.Event()
    allow_slow_finish = threading.Event()

    # Pre-warm cache with one text ("fast cached")
    def warm_handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["texts"]
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": rev,
                "dimension": 1024,
                "embeddings": [[1.0] + [0.0] * 1023 for _ in texts],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(warm_handler)) as warm_client:
        retriever.rank(
            "q", [{"id": "w", "text": "fast cached"}], top_k=1,
            client=warm_client, url="https://locktest.invalid", model="Qwen/Qwen3-Embedding-8B", timeout=10.0,
        )

    # Thread 1 blocks on slow HTTP for "slow uncached", then fails with 503.
    # Thread 2 must NOT block on `self._lock` while serving "fast cached".
    # Thread 3 waiting on "slow uncached" must wake after Thread 1 fails and succeed via its own fetch!
    slow_attempt = {"n": 0}

    def concurrent_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        texts = body["texts"]
        if body.get("input_type") == "passage" and "slow uncached" in texts:
            slow_attempt["n"] += 1
            if slow_attempt["n"] == 1:
                slow_started.set()
                allow_slow_finish.wait(timeout=5.0)
                return httpx.Response(503, json={"error": "transient failure"})
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": rev,
                "dimension": 1024,
                "embeddings": [[1.0] + [0.0] * 1023 for _ in texts],
            },
        )

    t1_err: list[Exception] = []
    t3_res: list[Any] = []

    def run_t1():
        with httpx.Client(transport=httpx.MockTransport(concurrent_handler)) as c1:
            try:
                retriever.rank(
                    "q", [{"id": "s", "text": "slow uncached"}], top_k=1,
                    client=c1, url="https://locktest.invalid", model="Qwen/Qwen3-Embedding-8B", timeout=10.0,
                )
            except Exception as exc:
                t1_err.append(exc)

    def run_t3():
        with httpx.Client(transport=httpx.MockTransport(concurrent_handler)) as c3:
            res, _ = retriever.rank(
                "q", [{"id": "s", "text": "slow uncached"}], top_k=1,
                client=c3, url="https://locktest.invalid", model="Qwen/Qwen3-Embedding-8B", timeout=10.0,
            )
            t3_res.append(res)

    th1 = threading.Thread(target=run_t1)
    th1.start()
    assert slow_started.wait(timeout=3.0)

    # Thread 2 runs while Thread 1 is stuck inside HTTP I/O — must finish fast (lock NOT held!)
    t2_start = time.monotonic()
    with httpx.Client(transport=httpx.MockTransport(concurrent_handler)) as c2:
        fast_out, _ = retriever.rank(
            "q", [{"id": "w", "text": "fast cached"}], top_k=1,
            client=c2, url="https://locktest.invalid", model="Qwen/Qwen3-Embedding-8B", timeout=10.0,
        )
    assert fast_out[0]["id"] == "w"
    assert (time.monotonic() - t2_start) < 1.5

    # Launch Thread 3 waiting on same in-flight key, then unblock Thread 1 to fail with 503
    th3 = threading.Thread(target=run_t3)
    th3.start()
    time.sleep(0.05)
    allow_slow_finish.set()
    th1.join(timeout=5.0)
    th3.join(timeout=5.0)

    assert len(t1_err) == 1 and isinstance(t1_err[0], DenseRetrievalError)
    assert len(t3_res) == 1 and t3_res[0][0]["id"] == "s"
    assert not retriever._inflight  # No leaked in-flight events


# =====================================================================
# PR-02: 8-Case Dense/Rerank Matrix, A3 Critic, A5 Writer, Healthcheck
# =====================================================================


@pytest.mark.parametrize(
    "embed_mode,rerank_mode,separate_embed_url,exp_strategy,exp_rerank_status",
    [
        ("ok", "ok", False, "hybrid_rerank", "used"),
        ("http_503", "ok", False, "sparse_rerank", "used"),
        ("timeout", "ok", False, "sparse_rerank", "used"),
        ("bad_dim", "ok", False, "sparse_rerank", "used"),
        ("ok", "http_503", False, "hybrid", "fallback"),
        ("http_503", "http_503", False, "sparse", "fallback"),
        ("unreachable", "ok", False, "sparse", "skipped"),
        ("unreachable", "ok", True, "sparse_rerank", "used"),
    ],
)
def test_pr02_dense_rerank_8_case_fallback_matrix(
    embed_mode: str,
    rerank_mode: str,
    separate_embed_url: bool,
    exp_strategy: str,
    exp_rerank_status: str,
):
    from agents.agent1_retrieval.tools.hybrid_pipeline import compute_strategy_and_fallback
    from agents.agent1_retrieval.tools.semantic_pipeline import enhance_with_dense_and_rerank
    from core.config import RunConfig, use_run_config

    rev_e = "a" * 40
    rev_r = "b" * 40

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            if embed_mode == "http_503":
                return httpx.Response(503)
            if embed_mode == "timeout":
                raise httpx.ReadTimeout("embed timed out", request=request)
            if embed_mode == "unreachable":
                raise httpx.ConnectError("embed host down", request=request)
            if embed_mode == "bad_dim":
                texts = json.loads(request.content)["texts"]
                return httpx.Response(
                    200,
                    json={
                        "model": "Qwen/Qwen3-Embedding-8B",
                        "revision": rev_e,
                        "dimension": 777,  # invalid dim
                        "embeddings": [[1.0] * 777 for _ in texts],
                    },
                )
            texts = json.loads(request.content)["texts"]
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-Embedding-8B",
                    "revision": rev_e,
                    "dimension": 4096,
                    "embeddings": [[1.0] + [0.0] * 4095 for _ in texts],
                },
            )
        if request.url.path == "/api/rerank":
            if rerank_mode == "http_503":
                return httpx.Response(503)
            cands = json.loads(request.content)["candidates"]
            scores = [float(i + 1) / (len(cands) + 1) for i in range(len(cands))]
            ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-Reranker-4B",
                    "revision": rev_r,
                    "scores": scores,
                    "ranked_indices": ranked,
                },
            )
        return httpx.Response(404)

    pool = [
        {"id": f"c{i}", "doc_id": "doc1", "page_no": i + 1, "text": f"Scientific result passage {i} with metric 9{i}%."}
        for i in range(4)
    ]
    cfg = RunConfig.capture(
        remote_inference_url="https://gateway.invalid",
        remote_embedding_url="https://embed-only.invalid" if separate_embed_url else "",
    ).with_overrides(
        EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
        RERANKER_MODEL="Qwen/Qwen3-Reranker-4B",
        REMOTE_TIMEOUT_SECONDS=15,
    )
    retriever = RemoteDenseRetriever()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client, use_run_config(cfg):
        docs, dense_trace, rerank_trace = enhance_with_dense_and_rerank(
            "What is the scientific metric?",
            pool[:3],
            pool,
            top_k=3,
            http_client=client,
            dense_retriever=retriever,
            enable_kaggle_dense=True,
            enable_gemini_dense=False,
            enable_rerank=True,
            keep_prefix=0,
            page_diverse=True,
        )

    strategy, _ = compute_strategy_and_fallback(dense_trace, rerank_trace)
    assert len(docs) == 3
    assert strategy == exp_strategy, f"dense={dense_trace} rerank={rerank_trace}"
    assert rerank_trace["status"] == exp_rerank_status


def test_pr02_a3_critic_protocol_draft_answer_and_all_4_states():
    from core.schemas import SummarizerCriticOutput

    gw = _MockGateway()
    app = build_specialist_fastapi_app(gw)
    client = TestClient(app)

    # 1. Server reads client's `answer` field (not just `draft_answer`) and prompts for `is_supported`
    resp = client.post(
        "/api/summarize/critic",
        json={
            "query": "What accuracy did ResNet-18 achieve?",
            "answer": "ResNet-18 achieved 95.2% accuracy.",
            "context": "ResNet-18 achieved 95.2% accuracy on CIFAR-10.",
            "claims": ["ResNet-18 achieved 95.2% accuracy."],
        },
    )
    assert resp.status_code == 200
    assert "ResNet-18 achieved 95.2% accuracy." in gw.gen_calls[-1]["prompt"]
    assert "is_supported" in (gw.gen_calls[-1]["system_instruction"] or "")
    parsed_approve = SummarizerCriticOutput.from_dict(resp.json())
    assert parsed_approve.action == "approve"
    assert parsed_approve.is_supported is True
    assert parsed_approve.confidence == pytest.approx(0.95)
    assert "supported" in parsed_approve.critique_rationale.lower()

    # 2. Strict anti-hallucination guard: approve WITHOUT is_supported=True must NOT pass as approve
    missing_sup = SummarizerCriticOutput.from_dict(
        {"action": "approve", "feedback": "Looks fine", "unsupported_claims": []}
    )
    assert missing_sup.is_supported is False
    assert missing_sup.action == "lower_confidence"
    assert missing_sup.critique_rationale == "Looks fine"  # `feedback` is now parsed cleanly

    # 3. Remaining 3 canonical Critic states
    rw = SummarizerCriticOutput.from_dict(
        {
            "action": "rewrite",
            "is_supported": False,
            "confidence": 0.4,
            "unsupported_claims": ["Claim X"],
            "issues_found": ["Wrong decimal"],
            "critique_rationale": "Fix Claim X.",
        }
    )
    assert rw.action == "rewrite" and rw.is_supported is False and rw.unsupported_claims == ["Claim X"]

    more = SummarizerCriticOutput.from_dict(
        {
            "action": "request_more_context",
            "is_supported": False,
            "confidence": 0.2,
            "missing_key_points": ["Table 3 test split"],
            "feedback": "Need Table 3.",
        }
    )
    assert more.action == "request_more_context" and more.critique_rationale == "Need Table 3."

    low = SummarizerCriticOutput.from_dict(
        {"action": "lower_confidence", "is_supported": False, "confidence": 0.35, "critique_rationale": "Ambiguous"}
    )
    assert low.action == "lower_confidence" and low.confidence == pytest.approx(0.35)


def test_pr02_a5_writer_claim_order_and_report_protocols():
    gw = _MockGateway()
    app = build_specialist_fastapi_app(gw)
    client = TestClient(app)

    r_order = client.post(
        "/api/writer",
        json={
            "query": "Summarize key results",
            "format": "claim_order",
            "claims": [
                {"index": 0, "claim_text": "Minor detail"},
                {"index": 1, "claim_text": "Headline accuracy 95.2%"},
            ],
        },
    )
    assert r_order.status_code == 200
    assert r_order.json()["claim_order"] == [1, 0]
    assert "claim_order" in (gw.gen_calls[-1]["system_instruction"] or "")

    r_report = client.post(
        "/api/writer",
        json={
            "query": "Summarize key results",
            "format": "markdown",
            "claims": [{"index": 0, "claim_text": "Headline accuracy 95.2%"}],
        },
    )
    assert r_report.status_code == 200
    assert "report" in r_report.json()


def test_pr02_healthcheck_truthful_components_and_verify_auth_ratelimit(monkeypatch):
    monkeypatch.setenv("REMOTE_INFERENCE_TOKEN", "health-secret")
    monkeypatch.setenv("MODAL_HEALTH_VERIFY_COOLDOWN_SECONDS", "60")
    gw = _MockGateway()
    app = build_specialist_fastapi_app(gw)
    client = TestClient(app)

    # Normal /health must NOT wake EmbeddingWorker or ReasoningWorker and reports truthful components
    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["configured_gpu_containers"] == 3
    assert body["local_gpus_attached"] == body["gpus_available"]
    assert body["components"]["reranker"]["loaded"] is True
    assert body["components"]["reranker"]["adapter_loaded"] is True
    assert body["components"]["embedding_worker"]["loaded"] is None
    assert body["components"]["embedding_worker"]["inference_verified"] is False
    assert gw.embed_calls == []
    assert gw.gen_calls == []

    # /health?verify=true requires auth (401 without token)
    assert client.get("/health?verify=true").status_code == 401

    # Authorized verify=true verifies local Reranker/NLI + EmbeddingWorker (without waking 32B ReasoningWorker)
    v1 = client.get("/health?verify=true", headers={"Authorization": "Bearer health-secret"})
    assert v1.status_code == 200
    v1_body = v1.json()
    assert v1_body["components"]["reranker"]["inference_verified"] is True
    assert v1_body["components"]["factcheck"]["inference_verified"] is True
    assert v1_body["components"]["embedding_worker"]["inference_verified"] is True
    assert v1_body["components"]["reasoning_worker"]["inference_verified"] is False
    assert len(gw.embed_calls) == 1
    assert len(gw.gen_calls) == 0

    # Immediate second verify=true must be rate-limited (HTTP 429) to prevent GPU cost abuse
    v2 = client.get("/health?verify=true", headers={"Authorization": "Bearer health-secret"})
    assert v2.status_code == 429
    assert "Retry-After" in v2.headers


# =====================================================================
# PR-03: RetrievalScope (6 Modes, Merge, Checkpoint, Cross-PDF, Manifest)
# =====================================================================


def _make_multipage_pdf(path, page_texts: list[str]):
    import fitz

    with fitz.open() as doc:
        for txt in page_texts:
            p = doc.new_page()
            if txt:
                p.insert_text((72, 72), txt)
        doc.save(path)
    return path


@pytest.mark.parametrize("mode_name", ["cpu_min", "cpu_max", "gemini", "gpu_finetune", "gpu_max", "hybrid"])
def test_pr03_retrieval_scope_enforced_across_all_6_modes_page5_seen_and_page99(tmp_path, monkeypatch, mode_name: str):
    from core.config import RunConfig, use_run_config
    from core.tools import clear_pdf_cache
    from modes.cpu_max.retrieval import CPUMaxRetrievalAgent
    from modes.cpu_min.retrieval import CPUMinRetrievalAgent
    from modes.gemini.retrieval import GeminiRetrievalAgent
    from modes.gpu_finetune.retrieval import GPUFinetuneRetrievalAgent
    from modes.gpu_max.retrieval import GPUMaxRetrievalAgent
    from modes.hybrid.retrieval import HybridRetrievalAgent
    from utils.llm_client import llm_client

    clear_pdf_cache()
    pdf = _make_multipage_pdf(
        tmp_path / f"six_pages_{mode_name}.pdf",
        [f"Page {i} discusses experiment metric value {80 + i}.5% on dataset Split-{i}." for i in range(1, 7)],
    )

    # Mock remote dense + rerank returning vectors for whatever pool is sent
    def mock_remote(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/api/embed":
            texts = body["texts"]
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-Embedding-8B",
                    "revision": "a" * 40,
                    "dimension": 1024,
                    "embeddings": [[1.0] + [0.0] * 1023 for _ in texts],
                },
            )
        if request.url.path == "/api/rerank":
            n = len(body["candidates"])
            scores = [1.0 / (i + 1) for i in range(n)]
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-Reranker-4B",
                    "revision": "b" * 40,
                    "scores": scores,
                    "ranked_indices": list(range(n)),
                },
            )
        return httpx.Response(404)

    cfg = RunConfig.capture(
        remote_inference_url="https://modal-scope.invalid",
        corpus_path=str(tmp_path / "empty.jsonl"),
    ).with_overrides(
        EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
        RERANKER_MODEL="Qwen/Qwen3-Reranker-4B",
        HYBRID_DENSE_ENABLED=True,
        HYBRID_RERANK_ENABLED=True,
        GPU_MAX_DENSE_ENABLED=True,
        GPU_MAX_RERANK_ENABLED=True,
        GPU_FINETUNE_DENSE_ENABLED=True,
        GPU_FINETUNE_RERANK_ENABLED=True,
        GEMINI_DENSE_ENABLED=False,
    )

    def _build_agent():
        if mode_name == "cpu_min":
            return CPUMinRetrievalAgent()
        if mode_name == "cpu_max":
            return CPUMaxRetrievalAgent()
        if mode_name == "gemini":
            return GeminiRetrievalAgent()
        if mode_name == "gpu_finetune":
            return GPUFinetuneRetrievalAgent(enable_dense=True, enable_rerank=True, enable_remote_router=False)
        if mode_name == "gpu_max":
            return GPUMaxRetrievalAgent(enable_dense=True, enable_rerank=True)
        return HybridRetrievalAgent(enable_dense=True, enable_rerank=True)

    # Stub capability probe & Ollama so hybrid/cpu_max never touch real network
    monkeypatch.setattr("utils.local_vulkan_setup.probe_all_capabilities", lambda **kw: {
        "gemini": {"online": False},
        "gpu_finetune": {"online": True},
        "gpu_max": {"online": True},
        "cpu_max": {"ollama_online": False},
    })
    monkeypatch.setattr("modes.hybrid.retrieval.probe_all_capabilities", lambda **kw: {
        "gemini": {"online": False},
        "gpu_finetune": {"online": True},
        "gpu_max": {"online": True},
        "cpu_max": {"ollama_online": False},
    })

    seen_page1 = [{
        "id": "old_p1_chunk",
        "doc_id": pdf.stem,
        "page_no": 1,
        "text": "Page 1 discusses experiment metric value 81.5% on dataset Split-1.",
    }]

    with httpx.Client(transport=httpx.MockTransport(mock_remote)) as client, use_run_config(cfg):
        monkeypatch.setattr(llm_client, "http_client", client)
        agent = _build_agent()

        # Case A: Ask Page 5 AFTER having read Page 1 in seen_chunks -> ONLY Page 5 allowed!
        res5 = agent.run({
            "query": "Chỉ tìm thông tin ở trang 5",
            "pdf_path": str(pdf),
            "pdf_paths": [str(pdf)],
            "seen_chunks": seen_page1,
            "document_schema": {"planner_source": "deterministic"},
            "top_k": 5,
        })
        assert res5["retrieved_docs"], f"{mode_name} returned no docs for valid page 5"
        returned_pages = {int(d.get("page_no") or 0) for d in res5["retrieved_docs"]}
        assert returned_pages == {5}, f"{mode_name} leaked pages: {returned_pages}"

        # Case B: Ask Page 99 in a 6-page PDF -> empty docs + NOT_FOUND_IN_DOCUMENT (zero fallback to pages 1-6!)
        res99 = agent.run({
            "query": "Chỉ tìm thông tin ở trang 99",
            "pdf_path": str(pdf),
            "pdf_paths": [str(pdf)],
            "document_schema": {"planner_source": "deterministic"},
            "top_k": 5,
        })
        assert res99["retrieved_docs"] == [], f"{mode_name} leaked pages for non-existent page 99"
        assert res99.get("answer_status") == "NOT_FOUND_IN_DOCUMENT"


def test_pr03_scope_edge_cases_ocr_fail_printed_offset_followup_cross_pdf_and_missing_doc_id(tmp_path):
    from agents.agent1_retrieval.tools.semantic_pipeline import rescue_math_equations_and_list_continuations
    from core.retrieval_scope import RetrievalScope, build_retrieval_scope, canonical_chunk_doc_key

    # 1. Existing physical page with failed OCR -> INSUFFICIENT_EVIDENCE (not NOT_FOUND_IN_DOCUMENT)
    pdf_6p = _make_multipage_pdf(
        tmp_path / "ocr_gap.pdf",
        ["Page 1 text", "Page 2 text", "Page 3 text", "", "Page 5 text", "Page 6 text"],
    )
    pool_ocr_gap = [
        {"id": f"p{i}", "doc_id": "ocr_gap", "source_path": str(pdf_6p), "page_no": i, "text": f"Page {i} text"}
        for i in (1, 2, 3, 5, 6)
    ] + [
        {"id": "p4_fail", "doc_id": "ocr_gap", "source_path": str(pdf_6p), "page_no": 4, "unit_type": "ocr_scan", "ocr_failed": True, "text": ""}
    ]
    sc_ocr = build_retrieval_scope("Nội dung ở trang 4 là gì?", pool_ocr_gap, pdf_paths=[str(pdf_6p)])
    assert sc_ocr.scope_valid is False
    assert sc_ocr.scope_error_code == "page_ocr_failed"
    assert sc_ocr.expected_answer_status() == "INSUFFICIENT_EVIDENCE"

    # 2. Printed page differs from physical PDF page (cover-offset: printed page 5 sits on physical page 7)
    pool_printed = [
        {"id": "p5_phys", "doc_id": "book", "page_no": 5, "text": "Cover preface text\n3"},
        {"id": "p7_phys", "doc_id": "book", "page_no": 7, "text": "Chapter 2 core theorem on page 5\n5"},
    ]
    sc_printed = build_retrieval_scope("Tóm tắt nội dung trang 5", pool_printed)
    assert sc_printed.scope_valid is True and sc_printed.strict_page_scope is True
    assert any(7 in pages for pages in sc_printed.allowed_pages.values())

    # 3. Follow-up switching from page 3 to page 8 cleanly updates scope instead of keeping page 3
    pool_10 = [{"id": f"c{i}", "doc_id": "paper", "page_no": i, "text": f"Content of page {i}"} for i in range(1, 11)]
    sc_p3 = build_retrieval_scope("Xem trang 3", pool_10)
    sc_p8 = build_retrieval_scope("Còn trang 8 thì sao?", pool_10, existing_scope=sc_p3.to_state_dict())
    assert sc_p8.requested_pages == [8]
    assert sc_p8.matches(pool_10[7]) and not sc_p8.matches(pool_10[2])

    # 4. Retry on the SAME query preserves existing scope
    sc_p8_retry = build_retrieval_scope("Còn trang 8 thì sao?", pool_10, existing_scope=sc_p8.to_state_dict())
    assert sc_p8_retry.to_state_dict() == sc_p8.to_state_dict()

    # 5. Cross-PDF equation rescue: PDF A page 7 MUST NOT pull PDF B page 7 equation
    #    (even when both PDFs share the exact same filename/doc_id with different sha256!)
    pdf_a_text = {
        "id": "a_p7_txt", "doc_id": "report", "document_sha256": "1" * 64,
        "page_no": 7, "unit_type": "text", "text": "Loss function optimization on page 7 of Paper A.",
    }
    pdf_b_eq = {
        "id": "b_p7_eq", "doc_id": "report", "document_sha256": "2" * 64,
        "page_no": 7, "unit_type": "equation", "text": "E = mc^2 equation in Paper B.",
    }
    pdf_a_eq = {
        "id": "a_p7_eq", "doc_id": "report", "document_sha256": "1" * 64,
        "page_no": 7, "unit_type": "equation", "text": "L_A = alpha * x equation in Paper A.",
    }
    rescued, added = rescue_math_equations_and_list_continuations(
        "What is the loss equation?",
        [pdf_a_text, pdf_b_eq, pdf_a_eq],
        [pdf_a_text],
        top_k=5,
    )
    rescued_ids = [d["id"] for d in rescued]
    assert "a_p7_eq" in rescued_ids
    assert "b_p7_eq" not in rescued_ids

    # 6. Missing doc_id on two chunks -> distinct canonical keys (never conflated)
    c_anon_1 = {"id": "anon_1", "page_no": 2, "text": "First unknown doc chunk"}
    c_anon_2 = {"id": "anon_2", "page_no": 2, "text": "Second unknown doc chunk"}
    assert canonical_chunk_doc_key(c_anon_1) != canonical_chunk_doc_key(c_anon_2)


def test_pr03_parallel_merge_order_independence_and_checkpoint_json_serialization():
    from api.research_runs import CHECKPOINT_STATE_KEYS
    from core.agent_executor import COMMON_TASK_STATE_KEYS, _merge_role_outputs
    from core.agent_protocol import AgentTask
    from core.checkpoint_provenance import fingerprint
    from core.db import _json_safe_snapshot
    from core.retrieval_scope import RetrievalScope

    assert "retrieval_scope" in CHECKPOINT_STATE_KEYS
    assert "retrieval_scope" in COMMON_TASK_STATE_KEYS

    # 1. Checkpoint JSON serialization: must store arrays [5], NEVER string "{5}", and stable fingerprint
    sc1 = RetrievalScope(
        document_ids={"docB", "docA"},
        document_hashes={"bbb", "aaa"},
        allowed_pages={"doc:docB": {7, 8}, "doc:docA": {5}},
        requested_pages=[8, 5, 7],
        strict_page_scope=True,
    )
    sc2 = RetrievalScope(
        document_ids={"docA", "docB"},
        document_hashes={"aaa", "bbb"},
        allowed_pages={"doc:docA": {5}, "doc:docB": {8, 7}},
        requested_pages=[5, 7, 8],
        strict_page_scope=True,
    )
    dumped1 = sc1.to_state_dict()
    dumped2 = sc2.to_state_dict()
    assert dumped1 == dumped2
    assert fingerprint(dumped1) == fingerprint(dumped2)
    snap_json = _json_safe_snapshot({"retrieval_scope": dumped1})
    assert '"{5}"' not in snap_json and "[5]" in snap_json
    restored = RetrievalScope.model_validate(json.loads(snap_json)["retrieval_scope"])
    assert restored.allowed_pages["doc:docA"] == {5}
    assert restored.allowed_pages["doc:docB"] == {7, 8}

    # 2. Parallel merge order independence (Branch A -> Branch B == Branch B -> Branch A)
    task_a = AgentTask(task_id="t_a", role="reader", objective="Read A", metadata={"target_doc_id": "docA"})
    task_b = AgentTask(task_id="t_b", role="reader", objective="Read B", metadata={"target_doc_id": "docB"})
    pay_a = {
        "source_units": [{"id": "ua5", "doc_id": "docA", "page_no": 5, "text": "A page 5"}],
        "retrieval_scope": RetrievalScope(
            document_ids={"docA"}, allowed_pages={"doc:docA": {5}}, requested_pages=[5], strict_page_scope=True
        ).to_state_dict(),
        "document_schema": {"retrieval_scope": {"selected_pdfs": ["a.pdf"], "allowed_pages": {"doc:docA": [5]}}},
    }
    pay_b = {
        "source_units": [{"id": "ub7", "doc_id": "docB", "page_no": 7, "text": "B page 7"}],
        "retrieval_scope": RetrievalScope(
            document_ids={"docB"}, allowed_pages={"doc:docB": {7}}, requested_pages=[7], strict_page_scope=True
        ).to_state_dict(),
        "document_schema": {"retrieval_scope": {"selected_pdfs": ["b.pdf"], "allowed_pages": {"doc:docB": [7]}}},
    }
    m_ab = _merge_role_outputs({"top_k": 5}, [(task_a, pay_a), (task_b, pay_b)], round_index=0)
    m_ba = _merge_role_outputs({"top_k": 5}, [(task_b, pay_b), (task_a, pay_a)], round_index=0)
    assert m_ab["retrieval_scope"] == m_ba["retrieval_scope"]
    assert m_ab["retrieval_scope"]["allowed_pages"] == {"doc:docA": [5], "doc:docB": [7]}
    assert m_ab["document_schema"]["retrieval_scope"] == m_ba["document_schema"]["retrieval_scope"]

    # 3. Root scope filters out stale out-of-scope `source_units` from base_state during merge
    root = RetrievalScope(
        document_ids={"docA"}, allowed_pages={"doc:docA": {5}}, requested_pages=[5], strict_page_scope=True
    ).to_state_dict()
    base_with_stale = {
        "top_k": 5,
        "retrieval_scope": root,
        "source_units": [{"id": "stale_p1", "doc_id": "docA", "page_no": 1, "text": "Old stale page 1"}],
    }
    m_strict = _merge_role_outputs(base_with_stale, [(task_a, pay_a)], round_index=1)
    assert [u["id"] for u in m_strict["source_units"]] == ["ua5"]


def test_pr03_run_manifest_preserves_hybrid_p2p_and_mode_specific_retrieval_flags():
    from api.run_manifest import manifest_event
    from core.config import RunConfig

    cfg = RunConfig.capture().with_overrides(
        EXECUTION_MODE="hybrid",
        SUPERVISOR_MODE="hybrid_p2p",
        GPU_FINETUNE_DENSE_ENABLED=False,
        GPU_FINETUNE_RERANK_ENABLED=False,
        GPU_FINETUNE_RERANK_KEEP_PREFIX=0,
        HYBRID_DENSE_ENABLED=True,
        HYBRID_RERANK_ENABLED=True,
        HYBRID_RERANK_KEEP_PREFIX=3,
    )
    ev = manifest_event(
        cfg, mode="hybrid", auto_scout=False, scout_enabled=False, reflection_loops=1, supervisor_mode="hybrid_p2p"
    )
    assert ev["configuration"]["supervisor_mode"] == "hybrid_p2p"
    assert ev["configuration"]["retrieval"]["dense_enabled"] is True
    assert ev["configuration"]["retrieval"]["rerank_enabled"] is True
    assert ev["configuration"]["retrieval"]["rerank_keep_prefix"] == 3


# =====================================================================
# PR-04: False Fractions, In-Cell Math, Line Charts & Suspect Visual Regions
# =====================================================================


def test_pr04_rejects_usda_false_fraction_and_preserves_real_math_in_table_cell(tmp_path):
    import fitz

    from core.tools import clear_pdf_cache, load_or_parse_selected_pdf

    clear_pdf_cache()
    pdf_path = tmp_path / "usda_like_table_rules.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=595, height=842)
        # Replicate USDA false-fraction pattern: horizontal rule between proper-noun rows
        page.insert_text((80, 120), "Iowa Ethanol", fontsize=11)
        page.draw_line((76, 126), (260, 126), width=0.8)
        page.insert_text((80, 140), "Minnesota Ethanol Nebraska Ethanol", fontsize=11)

        # Real standalone math fraction below must still be recovered
        page.insert_text((80, 250), "y =", fontsize=11)
        page.insert_text((112, 240), "a + b", fontsize=10)
        page.draw_line((108, 246), (144, 246), width=0.9)
        page.insert_text((116, 260), "d_k", fontsize=10)
        page.insert_text((260, 250), "(1)", fontsize=11)
        doc.save(pdf_path)

    chunks = load_or_parse_selected_pdf(str(pdf_path))
    eqs = [c for c in chunks if c.get("unit_type") == "equation"]
    assert not any("Ethanol" in str(e.get("text") or "") for e in eqs), f"False fraction leaked: {eqs}"
    assert any("a + b" in str(e.get("text") or "") and "d_k" in str(e.get("text") or "") for e in eqs)


def test_pr04_spineless_gridline_line_chart_and_page_level_suspect_visual_region(tmp_path):
    import fitz

    from core.tools import clear_pdf_cache, load_or_parse_selected_pdf

    clear_pdf_cache()
    pdf_path = tmp_path / "charts_and_suspects.pdf"
    with fitz.open() as doc:
        # Page 1: Real-world Excel/USDA-style line chart with horizontal gridlines & Y ticks (no solid Y spine)
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((90, 80), "Figure 1. Regional Ethanol Prices (USD/gal)", fontsize=11)
        for idx, (y_pos, lbl) in enumerate([(120, "3.0"), (160, "2.5"), (200, "2.0"), (240, "1.5")]):
            p1.insert_text((60, y_pos + 3), lbl, fontsize=9)
            p1.draw_line((95, y_pos), (360, y_pos), color=(0.8, 0.8, 0.8), width=0.6)
        for x_pos, xlbl in [(120, "2021"), (200, "2022"), (280, "2023"), (340, "2024")]:
            p1.insert_text((x_pos - 10, 255), xlbl, fontsize=9)
        # Chromatic line series
        pts = [(120, 200), (200, 160), (280, 140), (340, 180)]
        for a, b in zip(pts, pts[1:]):
            p1.draw_line(a, b, color=(0.1, 0.3, 0.85), width=1.6)

        # Page 2: Unparsed chromatic cluster (e.g. pie/radar/complex figure with no axis frame)
        p2 = doc.new_page(width=595, height=842)
        p2.insert_text((90, 95), "Figure 2. Complex Radar Distribution", fontsize=11)
        for k in range(6):
            p2.draw_rect(fitz.Rect(100 + k * 25, 130 + (k % 2) * 20, 120 + k * 25, 220), color=(0.85, 0.2, 0.2), fill=(0.9, 0.3, 0.2))
        doc.save(pdf_path)

    chunks = load_or_parse_selected_pdf(str(pdf_path))
    p1_charts = [c for c in chunks if c.get("page_no") == 1 and c.get("unit_type") == "chart"]
    assert p1_charts, "Expected spineless gridline line chart on Page 1 to be extracted"
    cm = p1_charts[0]["chart_metadata"]
    assert cm["chart_type"] == "line"
    assert cm["estimated_points"] and not cm["printed_points"]
    assert p1_charts[0]["needs_vision_verification"] is True

    p2_suspects = [
        c for c in chunks
        if c.get("page_no") == 2 and c.get("extraction_method") == "visual_region_unparsed"
    ]
    assert p2_suspects, "Expected page-level unparsed visual region detector to flag Page 2 complex figure"
    assert p2_suspects[0]["needs_vision_verification"] is True
    assert p2_suspects[0]["confidence"] <= 0.4
    assert "Figure 2" in p2_suspects[0]["text"]


# =====================================================================
# PR-05: Worker Capability Negotiation (Kaggle vs Modal) & Reranker Matrix
# =====================================================================


def test_pr05_worker_capability_negotiation_protects_kaggle_and_unlocks_modal():
    from agents.agent1_retrieval.tools.remote_rerank import rerank_passages
    from agents.agent1_retrieval.tools.worker_capabilities import (
        clear_worker_capabilities_cache,
        register_worker_capabilities,
        resolve_rerank_max_candidates,
    )

    clear_worker_capabilities_cache()
    kaggle_url = "https://legacy-kaggle.invalid"
    modal_url = "https://modal-triple-l4.invalid"

    # Undeclared legacy Kaggle worker -> safe ceiling 15 (never sends >15 candidates -> zero HTTP 422!)
    assert resolve_rerank_max_candidates(kaggle_url) == 15

    # Modal worker declares 30 candidates & 1024 tokens -> client automatically unlocks 30
    register_worker_capabilities(
        modal_url,
        {
            "worker_capabilities": {
                "embedding_dimension": 4096,
                "max_embedding_batch": 32,
                "max_rerank_candidates": 30,
                "max_rerank_tokens": 1024,
                "supports_input_type": True,
            }
        },
    )
    assert resolve_rerank_max_candidates(modal_url) == 30

    seen_counts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        cands = json.loads(request.content)["candidates"]
        seen_counts.append(len(cands))
        scores = [float(len(cands) - i) for i in range(len(cands))]
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Reranker-4B",
                "revision": "b" * 40,
                "scores": scores,
                "ranked_indices": list(range(len(cands))),
            },
        )

    cands_25 = [{"id": f"c{i}", "text": f"Passage text number {i}"} for i in range(25)]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rerank_passages("query", cands_25, client=client, url=kaggle_url, model="Qwen/Qwen3-Reranker-4B", timeout=10.0)
        rerank_passages("query", cands_25, client=client, url=modal_url, model="Qwen/Qwen3-Reranker-4B", timeout=10.0)

    assert seen_counts == [15, 25]


def test_pr05_reranker_benchmark_matrix_simulated_runs_all_6_configs_and_3_dimensions():
    from eval.benchmark_reranker_matrix import run_reranker_benchmark_matrix

    report = run_reranker_benchmark_matrix(mode="simulated")
    names = [r["name"] for r in report["reranker_matrix"]]
    assert names == ["Baseline", "A", "B", "C", "D", "E"]
    dims = [d["dimension"] for d in report["embedding_dimension_comparison"]]
    assert dims == [1024, 2048, 4096]
    # Expanded pool + keep_prefix=0 + 1024 tokens (Config D) should match or beat Baseline on deep-pool dev set
    by_name = {r["name"]: r for r in report["reranker_matrix"]}
    assert by_name["D"]["ndcg_at_5"] >= by_name["Baseline"]["ndcg_at_5"]


# =====================================================================
# PR-06: Persistent Full-Document Vector Index & Lifecycle States
# =====================================================================


def test_pr06_persistent_vector_index_500_chunks_lifecycle_and_cache_invalidation(tmp_path):
    from agents.agent1_retrieval.tools.vector_index import (
        PersistentVectorIndex,
        VectorIndexState,
    )

    idx = PersistentVectorIndex(db_path=tmp_path / "vector_index.db")
    doc_sha = "9" * 64
    chunks = [
        {
            "id": f"c_{i:03d}",
            "doc_id": "big_paper",
            "document_sha256": doc_sha,
            "page_no": (i // 5) + 1,
            "text": (
                f"Chunk {i}: Special needle metric 99.7% achieved on page 100."
                if i == 495
                else f"Chunk {i}: Generic background discussion of transformer models."
            ),
        }
        for i in range(500)
    ]

    active_rev = {"rev": "1" * 40, "dim": 1024, "fail": False}
    passage_embed_calls = {"n": 0}
    query_embed_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if active_rev["fail"]:
            return httpx.Response(503)
        body = json.loads(request.content.decode("utf-8"))
        if body.get("input_type") == "query":
            query_embed_calls["n"] += 1
        else:
            passage_embed_calls["n"] += 1
        d = active_rev["dim"]
        vecs = []
        for t in body["texts"]:
            if "needle" in t.lower() or "99.7" in t:
                vecs.append([1.0, 0.0] + [0.0] * (d - 2))
            else:
                vecs.append([0.0, 1.0] + [0.0] * (d - 2))
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": active_rev["rev"],
                "dimension": d,
                "embeddings": vecs,
            },
        )

    url = "https://embed-index.invalid"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # 1. Index all 500 chunks once -> state transitions PENDING -> BUILDING -> READY
        build_info = idx.index_document_chunks(
            chunks, document_sha256=doc_sha, client=client, url=url, model="Qwen/Qwen3-Embedding-8B"
        )
        assert build_info["state"] == VectorIndexState.READY.value
        assert build_info["embedded_now"] == 500
        assert passage_embed_calls["n"] > 0

        # 2. Query across ALL 500 chunks (chunk #495 is found — NO 48-chunk truncation!) with ZERO passage re-embeds!
        calls_before = passage_embed_calls["n"]
        ranked, rev, meta = idx.rank_full_document_pool(
            "What is the needle metric 99.7%?",
            chunks,
            top_k=5,
            client=client,
            url=url,
            model="Qwen/Qwen3-Embedding-8B",
            timeout=30.0,
        )
        assert ranked[0]["id"] == "c_495"
        assert meta["embedded_now"] == 0
        assert meta["cache_hits"] == 500
        assert passage_embed_calls["n"] == calls_before
        assert query_embed_calls["n"] == 1

        # 3. Changing model dimension (1024 -> 4096) marks old index STALE and builds new READY index
        active_rev["dim"] = 4096
        active_rev["rev"] = "2" * 40
        build_4096 = idx.index_document_chunks(
            chunks[:10], document_sha256=doc_sha, client=client, url=url, model="Qwen/Qwen3-Embedding-8B"
        )
        assert build_4096["state"] == VectorIndexState.READY.value
        statuses = idx.get_status(doc_sha)
        states_by_dim = {s["dimension"]: s["state"] for s in statuses if s["dimension"] > 0}
        assert states_by_dim[4096] == VectorIndexState.READY.value
        assert states_by_dim[1024] == VectorIndexState.STALE.value

        # 4. Failed build records FAILED state explicitly
        active_rev["fail"] = True
        with pytest.raises(DenseRetrievalError):
            idx.index_document_chunks(
                chunks[:5], document_sha256="8" * 64, client=client, url=url, model="Qwen/Qwen3-Embedding-8B"
            )
        failed_statuses = idx.get_status("8" * 64)
        assert any(s["state"] == VectorIndexState.FAILED.value for s in failed_statuses)

        # 5. Document deletion cleans all embeddings and statuses
        idx.invalidate_document(doc_sha)
        assert idx.get_status(doc_sha) == []


# =====================================================================
# PR-07: Three-Tier Agent Memory, Write Gates & Multi-Doc Isolation
# =====================================================================


def test_pr07_agent_memory_write_gates_superset_isolation_and_lifecycle(tmp_path):
    from datetime import datetime, timedelta, timezone

    from core.agent_memory import AgentMemory
    from core.memory_retriever import retrieve_agent_memories
    from core.memory_store import AgentMemoryStore
    from core.schemas import VerificationStatus

    store = AgentMemoryStore(db_path=tmp_path / "mem.db")
    hash_a = "a" * 64
    hash_b = "b" * 64
    hash_c = "c" * 64

    # 1. Semantic write gate MUST reject high-confidence unverified claim (confidence >= 0.75 alone is NOT enough!)
    bad_unverified = AgentMemory(
        agent_id="fact_checker",
        source_agent_id="fact_checker",
        source_run_id="run_1",
        owner_id="user1",
        workspace_id="ws1",
        memory_tier="semantic",
        memory_type="split_disambiguation",
        document_hashes=[hash_a],
        evidence_ids=["ev_1"],
        evidence_hashes=["eh_1"],
        content="Table 3 accuracy is validation split.",
        confidence=0.95,
        verification_status=VerificationStatus.PARTIAL_EVIDENCE.value,
    )
    ok, reason = store.save(bad_unverified, write_context={"evidence_verified": True})
    assert not ok and "semantic_verification_not_supported" in reason

    # 2. Unauthorized agent/memory_type MUST be rejected (e.g., writer cannot write semantic contradiction)
    bad_owner = AgentMemory(
        agent_id="writer",
        source_agent_id="writer",
        source_run_id="run_1",
        owner_id="user1",
        workspace_id="ws1",
        memory_tier="semantic",
        memory_type="contradiction",
        document_hashes=[hash_a],
        evidence_ids=["ev_1"],
        evidence_hashes=["eh_1"],
        content="Invalid write by writer.",
        confidence=0.95,
        verification_status=VerificationStatus.SUPPORTED.value,
    )
    ok2, reason2 = store.save(bad_owner, write_context={"user_accepted": True})
    assert not ok2 and "tier_not_permitted" in reason2

    # 3. Valid A4 Semantic memory passes ALL 4 conditions simultaneously (using VerificationStatus.SUPPORTED)
    good_a4 = AgentMemory(
        agent_id="fact_checker",
        source_agent_id="fact_checker",
        source_run_id="run_1",
        owner_id="user1",
        workspace_id="ws1",
        memory_tier="semantic",
        memory_type="split_disambiguation",
        document_hashes=[hash_a],
        evidence_ids=["ev_t3"],
        evidence_hashes=["eh_t3"],
        content="Accuracy in Table 3 is validation accuracy (88.4%), NOT test accuracy.",
        confidence=0.94,
        verification_status=VerificationStatus.SUPPORTED.value,
        model_revision="rev1",
    )
    ok3, _ = store.save(good_a4, write_context={"evidence_verified": True})
    assert ok3

    # 4. Valid Supervisor episodic orchestration memory
    good_sup = AgentMemory(
        agent_id="supervisor",
        source_agent_id="supervisor",
        source_run_id="run_1",
        owner_id="user1",
        workspace_id="ws1",
        memory_tier="episodic",
        memory_type="orchestration_strategy",
        document_hashes=[],
        content="For multi-table numeric queries, route A2 Reader with table verification before A3.",
        confidence=0.88,
        verification_status=VerificationStatus.SUPPORTED.value,
    )
    ok_sup, _ = store.save(good_sup, write_context={"run_verified": True})
    assert ok_sup

    # 5. Multi-document comparison memory (A + B) MUST NOT fire when only Paper A is selected!
    comp_ab = AgentMemory(
        agent_id="fact_checker",
        source_agent_id="fact_checker",
        source_run_id="run_2",
        owner_id="user1",
        workspace_id="ws1",
        memory_tier="semantic",
        memory_type="unit_disambiguation",
        document_hashes=[hash_a, hash_b],
        evidence_ids=["ev_a", "ev_b"],
        evidence_hashes=["eh_a", "eh_b"],
        content="Paper A reports latency in ms while Paper B reports latency in seconds.",
        confidence=0.92,
        verification_status=VerificationStatus.SUPPORTED.value,
    )
    assert store.save(comp_ab, write_context={"evidence_verified": True})[0]

    # Active = [hash_a] only -> gets good_a4, NEVER gets comp_ab (missing hash_b)!
    hits_a = retrieve_agent_memories(
        "fact_checker", "Table 3 test accuracy latency",
        owner_id="user1", workspace_id="ws1", active_document_hashes=[hash_a], store=store,
    )
    assert [h["memory_id"] for h in hits_a] == [good_a4.memory_id]

    # Active = [hash_a, hash_b] -> gets BOTH good_a4 and comp_ab!
    hits_ab = retrieve_agent_memories(
        "fact_checker", "latency units seconds ms",
        owner_id="user1", workspace_id="ws1", active_document_hashes=[hash_a, hash_b], store=store,
    )
    assert comp_ab.memory_id in {h["memory_id"] for h in hits_ab}

    # Active = [hash_c] (unrelated paper) OR different tenant user2 -> ZERO leakage!
    assert retrieve_agent_memories("fact_checker", "Table 3", owner_id="user1", workspace_id="ws1", active_document_hashes=[hash_c], store=store) == []
    assert retrieve_agent_memories("fact_checker", "Table 3", owner_id="user2", workspace_id="ws1", active_document_hashes=[hash_a], store=store) == []

    # 6. Expired memory & invalidated document memory are never returned
    expired = AgentMemory(
        agent_id="retrieval",
        source_agent_id="retrieval",
        source_run_id="run_3",
        owner_id="user1",
        workspace_id="ws1",
        memory_tier="episodic",
        memory_type="query_expansion",
        content="Old expired query strategy",
        confidence=0.9,
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=5),
    )
    assert store.save(expired, write_context={"useful_evidence": True})[0]
    assert retrieve_agent_memories("retrieval", "query strategy", owner_id="user1", workspace_id="ws1", store=store) == []

    # Invalidate hash_a (PDF deleted/re-uploaded) -> good_a4 AND comp_ab become inactive immediately!
    inv_cnt = store.invalidate_by_document_hash(hash_a, owner_id="user1")
    assert inv_cnt == 2
    assert retrieve_agent_memories("fact_checker", "Table 3", owner_id="user1", workspace_id="ws1", active_document_hashes=[hash_a, hash_b], store=store) == []


# =====================================================================
# PR-08: Cold-Start Isolation (Zero Gateway/Reasoning Requests on Embed-Only)
# =====================================================================


def test_pr08_direct_embedding_asgi_and_zero_gateway_requests_on_embed_only(tmp_path, monkeypatch):
    from agents.agent1_retrieval.tools.vector_index import PersistentVectorIndex
    from core.config import RunConfig, use_run_config
    from core.tools import clear_pdf_cache
    from modal_deploy.modal_server import build_embedding_fastapi_app
    from modes.hybrid.retrieval import HybridRetrievalAgent
    from utils.llm_client import llm_client
    from utils.local_vulkan_setup import (
        clear_split_probe_caches,
        probe_embedding_capabilities,
    )

    clear_pdf_cache()
    clear_split_probe_caches()
    monkeypatch.setenv("REMOTE_INFERENCE_TOKEN", "embed-tok")

    # 1. Direct EmbeddingWorker ASGI app returns 200 on /health and /api/embed cleanly
    class _MockEmbedWorker:
        model = object()
        model_id = "Qwen/Qwen3-Embedding-8B"
        revision = "a" * 40
        dim = 4096

        def _embed_local(self, texts: list[str], input_type: str = "auto") -> dict[str, Any]:
            return {
                "model": self.model_id,
                "revision": self.revision,
                "dimension": self.dim,
                "embeddings": [[1.0] + [0.0] * (self.dim - 1) for _ in texts],
                "tokens": 12,
            }

    emb_app = build_embedding_fastapi_app(_MockEmbedWorker())
    emb_tc = TestClient(emb_app)
    assert emb_tc.get("/health").status_code == 200
    assert emb_tc.post("/api/embed", json={"texts": ["hi"]}).status_code == 401
    r_ok = emb_tc.post(
        "/api/embed",
        headers={"Authorization": "Bearer embed-tok"},
        json={"texts": ["hello passage"], "input_type": "passage"},
    )
    assert r_ok.status_code == 200 and r_ok.json()["dimension"] == 4096

    # 2. Track EVERY outbound HTTP request host during upload indexing AND embedding-only retrieval:
    #    SpecialistGateway host MUST receive ZERO requests (not even /health!)
    gateway_hits: list[str] = []
    embed_hits: list[str] = []

    def fake_get(url: str, **kwargs):
        if "gateway.invalid" in url:
            gateway_hits.append(url)
            raise AssertionError(f"SpecialistGateway must NOT be probed during embedding-only! hit={url}")
        if "embed-c1.invalid" in url:
            embed_hits.append(url)
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "status": "online",
                    "ready": True,
                    "role": "embedding_worker",
                    "capabilities": {"embedding": True, "reranker": False},
                    "worker_capabilities": {
                        "embedding_dimension": 4096,
                        "max_embedding_batch": 32,
                        "supports_input_type": True,
                    },
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr("utils.local_vulkan_setup.cancellable_get", fake_get)

    def transport_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "gateway.invalid":
            gateway_hits.append(str(request.url))
            raise AssertionError(f"SpecialistGateway must NOT be called during embedding-only! hit={request.url}")
        embed_hits.append(str(request.url))
        texts = json.loads(request.content)["texts"]
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": "a" * 40,
                "dimension": 4096,
                "embeddings": [[1.0] + [0.0] * 4095 for _ in texts],
            },
        )

    pdf = _make_multipage_pdf(
        tmp_path / "coldstart_doc.pdf",
        ["Page 1 reports transfer learning accuracy 95.2%.", "Page 2 discusses dataset preprocessing."],
    )
    cfg = RunConfig.capture(
        remote_inference_url="https://gateway.invalid",
        remote_embedding_url="https://embed-c1.invalid",
        corpus_path=str(tmp_path / "empty.jsonl"),
    ).with_overrides(
        REMOTE_INFERENCE_TOKEN="embed-tok",
        EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
        HYBRID_DENSE_ENABLED=True,
        HYBRID_RERANK_ENABLED=False,
        GEMINI_DENSE_ENABLED=False,
    )

    with httpx.Client(transport=httpx.MockTransport(transport_handler)) as client, use_run_config(cfg):
        monkeypatch.setattr(llm_client, "http_client", client)

        # (a) Upload-time persistent indexing hits ONLY embed-c1.invalid
        vidx = PersistentVectorIndex(db_path=tmp_path / "cold_vidx.db")
        vidx.index_document_chunks(
            [{"id": "u1", "text": "Transfer learning accuracy 95.2%."}],
            document_sha256="7" * 64,
            client=client,
            url="https://embed-c1.invalid",
            model="Qwen/Qwen3-Embedding-8B",
        )

        # (b) Embedding-only HybridRetrievalAgent hits ONLY embed-c1.invalid (ZERO gateway probes!)
        agent = HybridRetrievalAgent(enable_dense=True, enable_rerank=False)
        out = agent.run({
            "query": "What is the transfer learning accuracy?",
            "pdf_path": str(pdf),
            "pdf_paths": [str(pdf)],
            "sub_queries": ["transfer learning accuracy"],
            "document_schema": {"planner_source": "deterministic"},
            "top_k": 2,
        })
        assert out["retrieved_docs"]
        # (c) Cached probe_embedding_capabilities does not re-hit network
        c_before = len(embed_hits)
        cap = probe_embedding_capabilities("https://embed-c1.invalid")
        assert cap["online"] is True
        assert len(embed_hits) == c_before

    assert gateway_hits == [], f"Unexpected SpecialistGateway calls: {gateway_hits}"
    assert len(embed_hits) >= 2


# =====================================================================
# PR-09: 6-Tuple Table F1, 10-Experiment Ablation, & Live Smoke Test
# =====================================================================


def test_pr09_6tuple_table_f1_catches_wrong_column_and_split_crosspage():
    from eval.benchmark_document_intelligence import (
        EXPECTED_MULTILEVEL_6TUPLES,
        compute_cross_page_stitch_accuracy,
        compute_table_cell_6tuple_metrics,
        run_document_intelligence_benchmark,
    )

    # 1. Right (row_header, value) placed under WRONG column_header must penalize Precision, Recall, and F1
    wrong_col_found = {
        ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset A / Test / Acc (%)", "81.2", "%"),  # swapped Val -> Test!
        ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset A / Val / Acc (%)", "80.4", "%"),   # swapped Test -> Val!
    }
    subset_expected = {
        ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset A / Val / Acc (%)", "81.2", "%"),
        ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset A / Test / Acc (%)", "80.4", "%"),
    }
    m_wrong = compute_table_cell_6tuple_metrics(wrong_col_found, subset_expected)
    assert m_wrong["hits"] == 0.0
    assert m_wrong["precision"] == 0.0
    assert m_wrong["recall"] == 0.0
    assert m_wrong["f1"] == 0.0

    # Extra spurious cell must penalize Precision and F1 even when Recall is 1.0
    spurious_found = set(subset_expected) | {
        ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset A / Val / Acc (%)", "99.9", "%")
    }
    m_extra = compute_table_cell_6tuple_metrics(spurious_found, subset_expected)
    assert m_extra["recall"] == 1.0
    assert m_extra["precision"] < 1.0
    assert m_extra["f1"] < 1.0

    # 2. Split logical_table_id across pages MUST be penalized even if all 30 rows exist
    split_chunks = [
        {
            "table_metadata": {
                "logical_table_id": "doc_ltab1",
                "spanned_pages": [1, 2],
                "raw_data_rows": [[f"Row_{i}"] for i in range(20)],
            }
        },
        {
            "table_metadata": {
                "logical_table_id": "doc_ltab2",  # Broken stitch!
                "spanned_pages": [3],
                "raw_data_rows": [[f"Row_{i}"] for i in range(20, 30)],
            }
        },
    ]
    assert compute_cross_page_stitch_accuracy(split_chunks, expected_pages=[1, 2, 3], expected_row_count=30) <= 0.5

    # 3. Full Document Intelligence benchmark must achieve 1.0 on strict 20-cell 6-tuple F1 & cross-page stitch
    assert len(EXPECTED_MULTILEVEL_6TUPLES) == 20
    res = run_document_intelligence_benchmark()
    assert res["multilevel_table_cell_precision"] == 1.0
    assert res["multilevel_table_cell_recall"] == 1.0
    assert res["multilevel_table_cell_f1"] == 1.0
    assert res["cross_page_stitch_accuracy"] == 1.0


def test_pr09_scientific_ablation_suite_disjoint_splits_zero_oracle_and_zero_leakage():
    from eval.ablation_benchmark import (
        ABLATION_EXPERIMENTS,
        _build_split_dataset,
        run_ablation_benchmark,
    )

    dev_chunks, dev_queries = _build_split_dataset("dev")
    ho_chunks, ho_queries = _build_split_dataset("holdout_test")

    # Dev and Holdout Test splits must have ZERO overlap in docs, chunks, or queries
    assert {c["doc_id"] for c in dev_chunks}.isdisjoint({c["doc_id"] for c in ho_chunks})
    assert {c["chunk_id"] for c in dev_chunks}.isdisjoint({c["chunk_id"] for c in ho_chunks})
    assert {q["id"] for q in dev_queries}.isdisjoint({q["id"] for q in ho_queries})

    report = run_ablation_benchmark(mode="local", split="holdout_test")
    assert report["uses_oracle_gold_in_simulated_worker"] is False
    assert report["uses_real_production_retrieval_and_audit"] is True
    assert report["uses_real_llm_models"] is False
    assert report["evaluation_tier"] == "offline_pipeline_harness"
    assert set(report["experiments"].keys()) == set(ABLATION_EXPERIMENTS)
    assert set(report["per_query_results"].keys()) == set(ABLATION_EXPERIMENTS)

    required_metrics = {
        "retrieval_recall_at_10",
        "ndcg_at_5",
        "citation_precision",
        "groundedness",
        "hallucination_rate",
        "unsupported_claim_rate",
        "refusal_rate",
        "true_refusal_rate",
        "over_refusal_rate",
        "end_to_end_task_success",
        "p95_latency_ms",
        "cost_per_correct_answer_usd",
        "actual_fallback_rate",
        "cross_pdf_leakage_count",
        "memories_written",
        "memories_read",
        "memories_applied",
    }
    for exp_name, metrics in report["experiments"].items():
        assert required_metrics.issubset(metrics.keys()), f"Missing metrics in {exp_name}"
        assert metrics["cross_pdf_leakage_count"] == 0, f"Cross-PDF leakage in {exp_name}"
        assert len(report["per_query_results"][exp_name]) == len(ho_queries)

    # Multi-Agent + Memory must measurably read, apply, and beat un-memoried Hub on split-conflation
    mem_m = report["experiments"]["multi_agent_memory"]
    hub_m = report["experiments"]["multi_agent_hub"]
    assert mem_m["memories_written"] >= 1
    assert mem_m["memories_read"] >= 1
    assert mem_m["memories_applied"] >= 1
    assert mem_m["hallucination_rate"] < hub_m["hallucination_rate"]
    assert mem_m["groundedness"] > hub_m["groundedness"] and mem_m["groundedness"] >= 0.85
    assert hub_m["citation_precision"] >= report["experiments"]["single_agent_rag"]["citation_precision"]


def test_pr09_modal_smoke_test_end_to_end_against_fastapi_testclient(monkeypatch):
    from fastapi.testclient import TestClient

    import modal_deploy.modal_server as ms
    import modal_deploy.smoke_test as st_mod

    monkeypatch.setenv("REMOTE_INFERENCE_TOKEN", "smoke-secret")

    class _SmokeEmbedWorker:
        def __init__(self):
            self.model = object()
            self.tokenizer = object()
            self.device = "cuda:0"
            self.revision = "f" * 40

        def _embed_local(self, texts: list[str], input_type: str = "auto") -> dict:
            return {
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": self.revision,
                "dimension": 4096,
                "embeddings": [[0.25] + [0.0] * 4095 for _ in texts],
            }

    gw_client = TestClient(ms.build_specialist_fastapi_app(_MockGateway(embed_dim=4096)))
    emb_client = TestClient(ms.build_embedding_fastapi_app(_SmokeEmbedWorker()))

    def routed_request(url: str, payload, tok: str):
        headers = {"Authorization": f"Bearer {tok}"} if tok else {}
        if url.startswith("https://embed-direct.invalid"):
            path = url[len("https://embed-direct.invalid"):]
            resp = emb_client.post(path, json=payload, headers=headers) if payload is not None else emb_client.get(path, headers=headers)
        else:
            path = url[len("https://gw-smoke.invalid"):]
            resp = gw_client.post(path, json=payload, headers=headers) if payload is not None else gw_client.get(path, headers=headers)
        try:
            body = resp.json()
        except Exception:
            body = resp.text
        return resp.status_code, body, {k.lower(): v for k, v in resp.headers.items()}

    out = st_mod.run_smoke_checks(
        "https://gw-smoke.invalid",
        token="smoke-secret",
        embedding_url="https://embed-direct.invalid",
        request_fn=routed_request,
        verbose=False,
    )
    assert out["checks"]["health"]["status"] == 200
    assert out["checks"]["openapi"]["status"] == 200
    assert out["checks"]["embed"]["dimension"] == 4096
    assert out["checks"]["critic"]["parsed_action"] == "approve"
    assert out["checks"]["critic"]["is_supported"] is True
    assert out["checks"]["writer_claim_order"]["claim_order"] == [1, 0]
    assert out["checks"]["generate"]["api_status"] == 200
    assert out["checks"]["generate"]["legacy_status"] == 200
    assert out["checks"]["health_verify"]["unauth_status"] == 401
    assert out["checks"]["health_verify"]["first_auth_status"] == 200
    assert out["checks"]["health_verify"]["repeat_status"] == 429
    assert out["checks"]["direct_embedding_worker"]["embed_status"] == 200


# =====================================================================
# Post-Review Hardening Regression Tests (DAG Scope, Memory x3 Modes,
# Real USDA Chart + Vision Handoff, Rerank Max-Tokens Runtime Telemetry)
# =====================================================================


def test_pr03_dag_and_fanout_preserve_scope_filter_prior_seen_and_keep_page99_status():
    from core.citation_audit import audit_claim_citations
    from core.graph import _enforce_scope_on_items
    from core.research_dag import execute_document_fanout_dag, execute_retrieval_dag
    from core.retrieval_scope import RetrievalScope
    from core.state import compute_context_hash

    scope_p5 = RetrievalScope(
        document_ids={"docA.pdf"},
        document_hashes={"sha_a"},
        allowed_pages={"sha256:sha_a": {5}},
        requested_pages=[5],
        strict_page_scope=True,
        scope_valid=True,
    ).to_state_dict()

    prev_seen_p1 = [
        {"id": "p1_c1", "doc_id": "docA.pdf", "document_sha256": "sha_a", "page_no": 1, "text": "Old page 1 text"}
    ]

    # Case 1 + 2 + 3: Two branches retrieve page 5 with prior seen page 1 -> NO page 1 leak, scope preserved!
    def _branch_p5(sub_q: str) -> dict[str, Any]:
        c = {"id": "p5_c1", "doc_id": "docA.pdf", "document_sha256": "sha_a", "page_no": 5, "text": "Page 5 exact fact"}
        return {
            "retrieved_docs": [c],
            "seen_chunks": [c],
            "retrieval_scope": scope_p5,
        }

    merged_u, trace_u = execute_retrieval_dag(
        ["sub_q_1", "sub_q_2"],
        _branch_p5,
        previous_seen_chunks=prev_seen_p1,
        retrieval_scope=scope_p5,
    )
    assert trace_u["status"] == "completed"
    assert merged_u.get("retrieval_scope") is not None
    assert [c["page_no"] for c in merged_u["retrieved_docs"]] == [5]
    assert {c["page_no"] for c in merged_u["seen_chunks"]} == {5}, f"Page 1 leaked: {merged_u['seen_chunks']}"

    # Case 4: Two branches report page 99 does not exist -> completed (NOT degraded), answer_status preserved!
    scope_p99 = RetrievalScope(
        document_ids={"docA.pdf"},
        document_hashes={"sha_a"},
        allowed_pages={},
        requested_pages=[99],
        strict_page_scope=True,
        scope_valid=False,
        scope_error_code="page_out_of_range",
        scope_error_message="Page 99 does not exist",
    ).to_state_dict()

    def _branch_p99(sub_q: str) -> dict[str, Any]:
        return {
            "retrieved_docs": [],
            "seen_chunks": [],
            "retrieval_scope": scope_p99,
            "answer_status": "NOT_FOUND_IN_DOCUMENT",
            "answer": "Tài liệu không có trang 99.",
        }

    merged_99, trace_99 = execute_retrieval_dag(
        ["page 99 a", "page 99 b"],
        _branch_p99,
        previous_seen_chunks=prev_seen_p1,
        retrieval_scope=scope_p99,
    )
    assert trace_99["status"] == "completed"
    assert merged_99["retrieved_docs"] == []
    assert merged_99["seen_chunks"] == []
    assert merged_99["answer_status"] == "NOT_FOUND_IN_DOCUMENT"
    assert merged_99.get("retrieval_scope") is not None

    # Case 5: Multi-PDF fan-out preserves scope & negative answer_status cleanly
    fan_99, fan_trace_99 = execute_document_fanout_dag(
        ["a.pdf", "b.pdf"],
        _branch_p99,
        previous_seen_chunks=prev_seen_p1,
        retrieval_scope=scope_p99,
    )
    assert fan_trace_99["status"] == "completed"
    assert fan_99["answer_status"] == "NOT_FOUND_IN_DOCUMENT"
    assert fan_99["seen_chunks"] == []
    assert fan_99.get("retrieval_scope") is not None

    # Case 6: A2 Reader input filter AND Citation Audit both block out-of-scope pages/PDFs
    mixed_units = [
        {"id": "u_p1", "doc_id": "docA.pdf", "document_sha256": "sha_a", "page_no": 1, "text": "Leaked page 1 fact 88.8%"},
        {"id": "u_p5", "doc_id": "docA.pdf", "document_sha256": "sha_a", "page_no": 5, "text": "Scoped page 5 fact 91.2%"},
    ]
    scoped_reader_in = _enforce_scope_on_items(mixed_units, scope_p5)
    assert [u["id"] for u in scoped_reader_in] == ["u_p5"]

    u_p1 = dict(mixed_units[0])
    u_p1["context_hash"] = compute_context_hash(u_p1["text"], u_p1["doc_id"], 1)
    audit_res = audit_claim_citations({
        "retrieval_scope": scope_p5,
        "source_units": [u_p1],
        "evidence_spans": [{
            "id": "sp_p1",
            "source_unit_id": "u_p1",
            "doc_id": "docA.pdf",
            "document_sha256": "sha_a",
            "page_no": 1,
            "quote": u_p1["text"],
            "context_hash": u_p1["context_hash"],
        }],
        "claims": [{"id": "c1", "text": "Fact is 88.8%.", "evidence_ids": ["sp_p1"]}],
        "verified_claims": [{"id": "c1", "claim": "Fact is 88.8%.", "status": "support", "evidence_ids": ["sp_p1"]}],
    })
    assert audit_res["claims"]["c1"]["status"] != "verified"


@pytest.mark.parametrize("sup_mode", ["pipeline", "hub", "hybrid_p2p"])
def test_pr07_memory_read_apply_write_works_across_all_three_orchestration_modes(tmp_path, monkeypatch, sup_mode):
    import hashlib

    import core.graph as graph_mod
    import core.memory_retriever as mr_mod
    import core.memory_store as ms_mod
    from core.config import RunConfig, use_run_config
    from core.memory_store import AgentMemoryStore
    from core.schemas import VerificationStatus
    from core.state import compute_context_hash

    iso_store = AgentMemoryStore(db_path=str(tmp_path / f"mem_{sup_mode}.db"))
    monkeypatch.setattr(ms_mod, "get_memory_store", lambda: iso_store)
    monkeypatch.setattr(mr_mod, "get_memory_store", lambda: iso_store)

    doc_a_txt = "Table 3 (Validation Split): Accuracy reached 91.2% on validation split, not test split."
    pdf_a = _make_multipage_pdf(tmp_path / f"paperA_{sup_mode}.pdf", [doc_a_txt])
    pdf_b = _make_multipage_pdf(tmp_path / f"paperB_{sup_mode}.pdf", ["Paper B achieved 77.0% test accuracy."])
    doc_a_hash = hashlib.sha256(pdf_a.read_bytes()).hexdigest()
    doc_b_hash = hashlib.sha256(pdf_b.read_bytes()).hexdigest()

    session_turn = {"n": 1}

    def fake_retrieval(st):
        cur_sha = doc_a_hash if session_turn["n"] in (1, 2) else doc_b_hash
        cur_doc = "paperA.pdf" if session_turn["n"] in (1, 2) else "paperB.pdf"
        txt = doc_a_txt if session_turn["n"] in (1, 2) else "Paper B achieved 77.0% test accuracy."
        chunk = {
            "id": f"u_{session_turn['n']}",
            "doc_id": cur_doc,
            "document_sha256": cur_sha,
            "page_no": 3,
            "text": txt,
            "context_hash": compute_context_hash(txt, cur_doc, 3),
        }
        return {"retrieved_docs": [chunk], "seen_chunks": [chunk]}

    def fake_reader(st):
        return {"source_units": list(st.get("retrieved_docs") or [])}

    def fake_summarizer(st):
        u = (st.get("source_units") or [{}])[0]
        if session_turn["n"] == 1:
            clm = "Table 3 reports 91.2% accuracy on the validation split, not the test split."
        elif session_turn["n"] == 2:
            # Deliberate split-conflation claim in Session 2!
            clm = "The test accuracy reported in Table 3 is 91.2%."
        else:
            clm = "Paper B achieved 77.0% test accuracy."
        sp_id = f"ev_{session_turn['n']}"
        return {
            "answer": clm,
            "critic_action": "approve",
            "evidence_spans": [{
                "id": sp_id,
                "source_unit_id": u["id"],
                "doc_id": u["doc_id"],
                "document_sha256": u["document_sha256"],
                "page_no": 3,
                "quote": u["text"],
                "context_hash": u["context_hash"],
            }],
            "claims": [{"id": "c1", "text": clm, "evidence_ids": [sp_id]}],
        }

    def fake_fact_checker(st):
        clm = (st.get("claims") or [{}])[0]
        return {
            "verified_claims": [{
                "id": "c1",
                "claim": clm.get("text", ""),
                "status": "support",
                "confidence": 0.94,
                "evidence_ids": clm.get("evidence_ids") or [],
            }],
            "rejected_claims": [],
            "evidence_gaps": [],
            "fact_check_label": "support",
            "verification_status": VerificationStatus.SUPPORTED.value,
        }

    def fake_writer(st):
        return {"final_report": st.get("answer") or "Report", "answer": st.get("answer") or "Report"}

    agents = {
        "scout": lambda st: {},
        "retrieval": fake_retrieval,
        "reader": fake_reader,
        "summarizer": fake_summarizer,
        "fact_checker": fake_fact_checker,
        "writer": fake_writer,
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda *a, **kw: agents)
    cfg = RunConfig.capture().with_overrides(
        AGENT_MEMORY_ENABLED=True,
        SUPERVISOR_MODE=sup_mode,
    )
    app = graph_mod.build_research_rag_graph(
        mode="cpu_min",
        supervisor_mode=sup_mode,
        auto_scout=False,
        parallel_retrieval=False,
        run_config=cfg,
    )

    with use_run_config(cfg):
        # Session 1 (PDF A): Fact-Checker verifies & persists semantic memory
        session_turn["n"] = 1
        out1 = app.invoke({
            "query": "What accuracy is reported in Table 3?",
            "pdf_path": str(pdf_a),
            "pdf_paths": [str(pdf_a)],
            "owner_id": "manh",
            "workspace_id": "ws_1",
            "run_id": f"run1_{sup_mode}",
            "document_scope": [{"id": "paperA.pdf", "path": str(pdf_a), "sha256": doc_a_hash}],
        })
        fc_mem_evs_1 = [
            e for e in (out1.get("reasoning_trace") or [])
            if isinstance(e, dict) and e.get("action") == "agent_memory_lifecycle" and e.get("agent") == "fact_checker"
        ]
        assert fc_mem_evs_1 and fc_mem_evs_1[-1]["memories_written"] >= 1

        # Session 2 (PDF A): Fact-Checker reads & APPLIES verified memory to catch split conflation!
        session_turn["n"] = 2
        out2 = app.invoke({
            "query": "What is the test accuracy in Table 3?",
            "pdf_path": str(pdf_a),
            "pdf_paths": [str(pdf_a)],
            "owner_id": "manh",
            "workspace_id": "ws_1",
            "run_id": f"run2_{sup_mode}",
            "document_scope": [{"id": "paperA.pdf", "path": str(pdf_a), "sha256": doc_a_hash}],
        })
        fc_mem_evs_2 = [
            e for e in (out2.get("reasoning_trace") or [])
            if isinstance(e, dict) and e.get("action") == "agent_memory_lifecycle" and e.get("agent") == "fact_checker"
        ]
        assert fc_mem_evs_2
        assert fc_mem_evs_2[-1]["memories_read"] >= 1
        assert fc_mem_evs_2[-1]["memories_applied"] >= 1
        assert out2.get("fact_check_label") == "contradict"

        # Session 3 (PDF B): ZERO memories from PDF A may leak into PDF B!
        session_turn["n"] = 3
        out3 = app.invoke({
            "query": "What is the test accuracy in Table 3?",
            "pdf_path": str(pdf_b),
            "pdf_paths": [str(pdf_b)],
            "owner_id": "manh",
            "workspace_id": "ws_1",
            "run_id": f"run3_{sup_mode}",
            "document_scope": [{"id": "paperB.pdf", "path": str(pdf_b), "sha256": doc_b_hash}],
        })
        fc_mem_evs_3 = [
            e for e in (out3.get("reasoning_trace") or [])
            if isinstance(e, dict) and e.get("action") == "agent_memory_lifecycle" and e.get("agent") == "fact_checker"
        ]
        assert fc_mem_evs_3 and fc_mem_evs_3[-1]["memories_read"] == 0


def test_pr04_usda_layout_zero_fake_equations_chart_units_legends_and_reader_vision_handoff(tmp_path, monkeypatch):
    import fitz

    from core.figure_qa import add_figure_evidence
    from core.pdf_ingest import clear_ingest_caches
    from core.tools import clear_pdf_cache, load_or_parse_selected_pdf

    pdf_path = tmp_path / "usda_like.pdf"
    doc = fitz.open()
    page = doc.new_page(width=792, height=612)
    # Outer page border frame + left table containing dates & price ranges (previously triggered fake fractions!)
    page.draw_rect(fitz.Rect(16, 33, 777, 590), color=(0, 0, 0), width=1.5)
    page.draw_line(fitz.Point(541, 33), fitz.Point(541, 590), color=(0, 0, 0), width=1.5)
    page.draw_line(fitz.Point(16, 46), fitz.Point(541, 46), color=(0, 0, 0), width=1.0)
    page.insert_text((30, 42), "W/E 02/24/17   Last Week   Year Ago   Fri, Feb 24, 2017", fontsize=8)
    page.insert_text((30, 60), "Ethanol ($/gal) Iowa   1.35 - 1.42   1.38 - 1.43   1.27 - 1.35", fontsize=8)
    page.draw_line(fitz.Point(16, 66), fitz.Point(541, 66), color=(0, 0, 0), width=0.8)
    page.insert_text((30, 78), "Minnesota Ethanol   1.38 - 1.48", fontsize=8)

    # Right-side bordered multi-series line chart (Iowa Ethanol, $/gal, 3 series: 2017, 2016, 5 Yr Avg)
    page.draw_rect(fitz.Rect(544, 36, 765, 215), color=(0, 0, 0), width=0.8)
    page.insert_text((628, 52), "Iowa Ethanol", fontsize=9)
    page.insert_text((550, 118), "$/gal", fontsize=7)
    # Axes + gray gridlines
    page.draw_line(fitz.Point(584, 60), fitz.Point(584, 182), color=(0, 0, 0), width=1.0)
    page.draw_line(fitz.Point(584, 182), fitz.Point(750, 182), color=(0, 0, 0), width=1.0)
    for gy, lbl in [(60, "2.60"), (90, "2.20"), (120, "1.80"), (150, "1.40"), (182, "1.00")]:
        page.draw_line(fitz.Point(584, gy), fitz.Point(750, gy), color=(0.5, 0.5, 0.5), width=0.5)
        page.insert_text((564, gy + 3), lbl, fontsize=7)
    for mx, mlbl in [(588, "J"), (615, "F"), (642, "M"), (670, "A"), (700, "M"), (735, "D")]:
        page.insert_text((mx, 191), mlbl, fontsize=7)
    # 3 series (including short 2017 red series!)
    sh = page.new_shape()
    sh.draw_polyline([fitz.Point(586, 152), fitz.Point(598, 154), fitz.Point(612, 150)])
    sh.finish(color=(1.0, 0.0, 0.0), width=1.4)
    sh.commit()
    sh2 = page.new_shape()
    sh2.draw_polyline([fitz.Point(586, 160), fitz.Point(640, 145), fitz.Point(700, 130), fitz.Point(746, 148)])
    sh2.finish(color=(0.0, 0.69, 0.94), width=1.4)
    sh2.commit()
    sh3 = page.new_shape()
    sh3.draw_polyline([fitz.Point(586, 108), fitz.Point(640, 102), fitz.Point(700, 96), fitz.Point(746, 114)])
    sh3.finish(color=(0.0, 0.0, 0.0), width=1.4)
    sh3.commit()
    # Legend horizontal line swatches below X-axis
    page.draw_line(fitz.Point(580, 207), fitz.Point(604, 207), color=(1.0, 0.0, 0.0), width=1.4)
    page.insert_text((608, 210), "2017", fontsize=7)
    page.draw_line(fitz.Point(638, 207), fitz.Point(662, 207), color=(0.0, 0.69, 0.94), width=1.4)
    page.insert_text((666, 210), "2016", fontsize=7)
    page.draw_line(fitz.Point(696, 207), fitz.Point(720, 207), color=(0.0, 0.0, 0.0), width=1.4)
    page.insert_text((724, 210), "5 Yr Avg", fontsize=7)
    doc.save(str(pdf_path))
    doc.close()

    clear_pdf_cache()
    clear_ingest_caches()
    units = load_or_parse_selected_pdf(str(pdf_path))
    eqs = [u for u in units if u.get("unit_type") == "equation"]
    charts = [u for u in units if u.get("unit_type") == "chart"]
    assert eqs == [], f"Fake equations leaked from USDA table: {eqs}"
    assert len(charts) == 1
    cm = charts[0]["chart_metadata"]
    assert cm["caption"] == "Iowa Ethanol"
    assert cm["y_unit"] == "$/gal"
    assert {s["name"] for s in cm["series"]} == {"2017", "2016", "5 Yr Avg"}
    assert charts[0]["needs_vision_verification"] is True
    assert cm["printed_points"] == []
    assert len(cm["estimated_points"]) >= 6

    # End-to-end A2 Reader pipeline -> Vision handoff WITHOUT mocking `_resolve_vision_provider`!
    import core.figure_qa as fqa
    from agents.agent2_reader.tools.reader_pipeline import build_source_units_from_docs
    from core.config import RunConfig, use_run_config

    unparsed_region = {
        "id": "fig_unparsed_1",
        "doc_id": "usda_like.pdf",
        "page_no": 1,
        "unit_type": "figure",
        "source_path": str(pdf_path),
        "bbox": [544.0, 36.0, 765.0, 215.0],
        "text": "[Unparsed Visual Region] Embedded chart graphic",
        "needs_vision_verification": True,
        "figure_metadata": {"needs_vision_verification": True, "reason": "unparsed_visual_region"},
    }
    reader_units_obj, *_ = build_source_units_from_docs([charts[0], unparsed_region], limit=10)
    reader_units = [u.to_dict() for u in reader_units_obj]

    vision_calls: list[bytes] = []
    monkeypatch.setattr(
        fqa,
        "read_figure",
        lambda png, query, mode="": (
            vision_calls.append(png)
            or {"method": "vision", "text": "Iowa Ethanol 2017 Jan-Feb is approximately 1.40 $/gal."}
        ),
    )
    cfg_vis = RunConfig.capture().with_overrides(
        FIGURE_VISION_PROVIDER="ollama",
        FIGURE_VISION_MODEL="qwen2.5vl",
    )
    with use_run_config(cfg_vis):
        reader_out = add_figure_evidence(
            {"query": "What is Iowa Ethanol 2017 price in the chart?", "pdf_path": str(pdf_path), "pdf_paths": [str(pdf_path)]},
            {"source_units": reader_units, "reasoning_trace": []},
            mode="hybrid",
        )
    assert len(vision_calls) >= 2
    vis_ev = next(
        e for e in (reader_out.get("reasoning_trace") or [])
        if isinstance(e, dict) and e.get("action") == "vision_verification_completed"
    )
    assert vis_ev["attempted_count"] == 2
    assert vis_ev["verified_count"] >= 1
    verified_chart = next(u for u in reader_out["source_units"] if u.get("unit_type") == "chart")
    assert verified_chart["vision_verification"]["checked"] is True
    assert verified_chart["vision_verification"]["method"] == "vision"
    assert "1.40 $/gal" in verified_chart["vision_verification"]["vision_text"]
    assert "[Vision Verification" not in verified_chart["text"]

    # When Vision returns `unavailable`, `attempted_count` must separate from `verified_count` (0!)
    monkeypatch.setattr(fqa, "read_figure", lambda png, query, mode="": {"method": "unavailable", "text": ""})
    with use_run_config(cfg_vis):
        unavail_out = add_figure_evidence(
            {"query": "What is Iowa Ethanol 2017 price in the chart?", "pdf_path": str(pdf_path), "pdf_paths": [str(pdf_path)]},
            {"source_units": [dict(u) for u in reader_units], "reasoning_trace": []},
            mode="hybrid",
        )
    unavail_ev = next(
        e for e in (unavail_out.get("reasoning_trace") or [])
        if isinstance(e, dict) and e.get("action") == "vision_verification_completed"
    )
    assert unavail_ev["attempted_count"] == 2
    assert unavail_ev["verified_count"] == 0


def test_pr05_reranker_max_tokens_server_and_matrix_actual_runtime_telemetry(monkeypatch):
    from fastapi.testclient import TestClient

    import modal_deploy.modal_server as ms
    from eval.benchmark_reranker_matrix import run_reranker_benchmark_matrix

    monkeypatch.setenv("REMOTE_INFERENCE_TOKEN", "tok-rk")
    captured_max_lens: list[int | None] = []

    class _MaxLenGateway(_MockGateway):
        def _rerank_local(self, query: str, candidates: list[str], *, max_length=None):
            captured_max_lens.append(max_length)
            return super()._rerank_local(query, candidates)

    client = TestClient(ms.build_specialist_fastapi_app(_MaxLenGateway()))
    r512 = client.post(
        "/api/rerank",
        json={"query": "q", "candidates": ["a", "b"], "max_tokens": 512},
        headers={"Authorization": "Bearer tok-rk"},
    )
    r1024 = client.post(
        "/api/rerank",
        json={"query": "q", "candidates": ["a", "b"], "max_tokens": 1024},
        headers={"Authorization": "Bearer tok-rk"},
    )
    assert r512.status_code == 200 and r512.json()["effective_max_tokens"] == 512
    assert r512.headers.get("x-research-rerank-max-tokens") == "512"
    assert r1024.status_code == 200 and r1024.json()["effective_max_tokens"] == 1024
    assert r1024.headers.get("x-research-rerank-max-tokens") == "1024"
    assert captured_max_lens == [512, 1024]

    # Verify benchmark_reranker_matrix logs ALL 7 actual runtime fields and genuinely changes pool & max_tokens
    rep = run_reranker_benchmark_matrix(mode="simulated")
    by_name = {r["name"]: r for r in rep["reranker_matrix"]}
    for cfg_row in rep["reranker_matrix"]:
        for req_key in (
            "actual_embedding_dimension",
            "actual_dense_pool_size",
            "actual_rerank_candidates",
            "actual_reranker_max_tokens",
            "actual_keep_prefix",
            "model_revision",
            "fallback_reason",
        ):
            assert req_key in cfg_row, f"Missing runtime telemetry key {req_key} in {cfg_row['name']}"
    assert by_name["Baseline"]["actual_dense_pool_size"] == 48
    assert by_name["B"]["actual_dense_pool_size"] > 48
    assert by_name["C"]["actual_reranker_max_tokens"] == 512
    assert by_name["D"]["actual_reranker_max_tokens"] == 1024
    assert by_name["Baseline"]["actual_keep_prefix"] == 3
    assert by_name["D"]["actual_keep_prefix"] == 0


# =====================================================================
# Review v2 Strict Hardening Regression Tests (Zero-Mask Verification)
# =====================================================================


@pytest.mark.parametrize("sup_mode", ["pipeline", "hub", "hybrid_p2p"])
def test_v2_pr07_cross_tenant_owner_workspace_isolation_same_pdf_reads_zero(tmp_path, monkeypatch, sup_mode):
    import hashlib
    import sqlite3

    import core.graph as graph_mod
    import core.memory_retriever as mr_mod
    import core.memory_store as ms_mod
    from core.config import RunConfig, use_run_config
    from core.memory_store import AgentMemoryStore
    from core.schemas import VerificationStatus
    from core.state import compute_context_hash

    db_file = tmp_path / f"tenant_{sup_mode}.db"
    iso_store = AgentMemoryStore(db_path=str(db_file))
    monkeypatch.setattr(ms_mod, "get_memory_store", lambda: iso_store)
    monkeypatch.setattr(mr_mod, "get_memory_store", lambda: iso_store)

    doc_txt = "Table 3 (Validation Split): Accuracy reached 91.2% on validation split, not test split."
    pdf_a = _make_multipage_pdf(tmp_path / f"shared_{sup_mode}.pdf", [doc_txt])
    doc_hash = hashlib.sha256(pdf_a.read_bytes()).hexdigest()

    turn = {"n": 1}

    def fake_retrieval(st):
        chunk = {
            "id": f"u_{turn['n']}",
            "doc_id": "shared.pdf",
            "document_sha256": doc_hash,
            "page_no": 3,
            "text": doc_txt,
            "context_hash": compute_context_hash(doc_txt, "shared.pdf", 3),
        }
        return {"retrieved_docs": [chunk], "seen_chunks": [chunk]}

    def fake_reader(st):
        return {"source_units": list(st.get("retrieved_docs") or [])}

    def fake_summarizer(st):
        u = (st.get("source_units") or [{}])[0]
        clm = (
            "Table 3 reports 91.2% accuracy on the validation split, not the test split."
            if turn["n"] == 1
            else "The test accuracy reported in Table 3 is 91.2%."
        )
        sp_id = f"ev_{turn['n']}"
        return {
            "answer": clm,
            "critic_action": "approve",
            "evidence_spans": [{
                "id": sp_id,
                "source_unit_id": u["id"],
                "doc_id": u["doc_id"],
                "document_sha256": u["document_sha256"],
                "page_no": 3,
                "quote": u["text"],
                "context_hash": u["context_hash"],
            }],
            "claims": [{"id": "c1", "text": clm, "evidence_ids": [sp_id]}],
        }

    def fake_fact_checker(st):
        clm = (st.get("claims") or [{}])[0]
        return {
            "verified_claims": [{
                "id": "c1",
                "claim": clm.get("text", ""),
                "status": "support",
                "confidence": 0.94,
                "evidence_ids": clm.get("evidence_ids") or [],
            }],
            "rejected_claims": [],
            "evidence_gaps": [],
            "fact_check_label": "support",
            "verification_status": VerificationStatus.SUPPORTED.value,
        }

    agents = {
        "scout": lambda st: {},
        "retrieval": fake_retrieval,
        "reader": fake_reader,
        "summarizer": fake_summarizer,
        "fact_checker": fake_fact_checker,
        "writer": lambda st: {"final_report": st.get("answer") or "Report", "answer": st.get("answer") or "Report"},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda *a, **kw: agents)
    cfg = RunConfig.capture().with_overrides(AGENT_MEMORY_ENABLED=True, SUPERVISOR_MODE=sup_mode)
    app = graph_mod.build_research_rag_graph(
        mode="cpu_min", supervisor_mode=sup_mode, auto_scout=False, parallel_retrieval=False, run_config=cfg
    )

    with use_run_config(cfg):
        # Owner 1 (`alice/ws_2`) writes verified semantic memory for PDF A
        turn["n"] = 1
        app.invoke({
            "query": "What accuracy is reported in Table 3?",
            "pdf_path": str(pdf_a),
            "pdf_paths": [str(pdf_a)],
            "owner_id": "alice",
            "workspace_id": "ws_2",
            "run_id": f"alice_run_{sup_mode}",
            "document_scope": [{"id": "shared.pdf", "path": str(pdf_a), "sha256": doc_hash}],
        })

        # Verify SQLite stores exact owner/workspace (`alice`, `ws_2`), NEVER `shared/default`
        with sqlite3.connect(str(db_file)) as conn:
            rows = conn.execute("SELECT DISTINCT owner_id, workspace_id FROM agent_memories").fetchall()
        assert rows == [("alice", "ws_2")], f"Expected exact tenant ('alice', 'ws_2'), got {rows}"

        # Owner 2 (`bob/ws_1`) on the EXACT SAME PDF must read 0 memories and apply 0!
        turn["n"] = 2
        out_bob = app.invoke({
            "query": "What is the test accuracy in Table 3?",
            "pdf_path": str(pdf_a),
            "pdf_paths": [str(pdf_a)],
            "owner_id": "bob",
            "workspace_id": "ws_1",
            "run_id": f"bob_run_{sup_mode}",
            "document_scope": [{"id": "shared.pdf", "path": str(pdf_a), "sha256": doc_hash}],
        })
        bob_evs = [
            e for e in (out_bob.get("reasoning_trace") or [])
            if isinstance(e, dict) and e.get("action") == "agent_memory_lifecycle"
        ]
        assert bob_evs and all(e["memories_read"] == 0 and e["memories_applied"] == 0 for e in bob_evs)

        # Same owner (`alice`) in a DIFFERENT workspace (`ws_other`) must ALSO read 0!
        out_ws = app.invoke({
            "query": "What is the test accuracy in Table 3?",
            "pdf_path": str(pdf_a),
            "pdf_paths": [str(pdf_a)],
            "owner_id": "alice",
            "workspace_id": "ws_other",
            "run_id": f"alice_wsother_{sup_mode}",
            "document_scope": [{"id": "shared.pdf", "path": str(pdf_a), "sha256": doc_hash}],
        })
        ws_evs = [
            e for e in (out_ws.get("reasoning_trace") or [])
            if isinstance(e, dict) and e.get("action") == "agent_memory_lifecycle"
        ]
        assert ws_evs and all(e["memories_read"] == 0 and e["memories_applied"] == 0 for e in ws_evs)


def test_v2_pr07_evidence_traceability_stale_seen_chunks_metric_guard_and_scout(tmp_path):
    from core.config import RunConfig, use_run_config
    from core.memory_retriever import (
        _detect_split_conflation_from_memory,
        collect_active_document_hashes,
        inject_role_memories,
        record_verified_role_memories,
    )
    from core.memory_store import AgentMemoryStore
    from core.schemas import VerificationStatus

    store = AgentMemoryStore(db_path=str(tmp_path / "strict_mem.db"))
    cfg = RunConfig.capture().with_overrides(AGENT_MEMORY_ENABLED=True)

    with use_run_config(cfg):
        # 1. Fact-Checker write with nonexistent evidence_id and empty spans/units MUST write 0!
        written_bogus = record_verified_role_memories(
            "fact_checker",
            {
                "query": "What is accuracy?",
                "owner_id": "alice",
                "workspace_id": "ws_1",
                "document_scope": [{"sha256": "sha_real"}],
                "evidence_spans": [],
                "source_units": [],
            },
            {
                "verified_claims": [{
                    "id": "c_fake",
                    "claim": "Table 3 reports 98.5% validation accuracy.",
                    "status": "support",
                    "confidence": 0.99,
                    "evidence_ids": ["nonexistent_span_id"],
                }],
                "verification_status": VerificationStatus.SUPPORTED.value,
            },
            store=store,
        )
        assert written_bogus == []

        # 2. Active doc hash collection MUST ignore stale `seen_chunks` from another PDF A when only B is selected
        hashes = collect_active_document_hashes({
            "document_scope": [{"sha256": "sha_b"}],
            "seen_chunks": [{"id": "old_a", "document_sha256": "sha_a", "page_no": 1, "text": "Old A"}],
        })
        assert hashes == ["sha_b"]

        # 3. Metric-family & subject guard: "Validation accuracy 98.5%" MUST NOT reject "Test recall of a different model was 98.5%."
        assert (
            _detect_split_conflation_from_memory(
                "Test recall of a different model was 98.5%.",
                "Table 3 reports Validation accuracy 98.5% for Model X.",
            )
            is None
        )
        # Same metric + same table/entity MUST still be caught!
        assert (
            _detect_split_conflation_from_memory(
                "Table 3 reports test accuracy 98.5% for Model X.",
                "Table 3 reports Validation accuracy 98.5% for Model X, not test accuracy.",
            )
            is not None
        )

        # 4. Scout memory branch writes verified paper discovery, and passive hint attachment counts memories_applied == 0
        scout_ids = record_verified_role_memories(
            "scout",
            {
                "query": "perovskite solar efficiency",
                "owner_id": "alice",
                "workspace_id": "ws_1",
                "document_scope": [{"sha256": "sha_solar"}],
            },
            {
                "scout_results": [{"title": "Perovskite Solar 2025", "path": "solar_2025.pdf", "verified": True}],
            },
            store=store,
        )
        assert len(scout_ids) == 1
        _enr, tel = inject_role_memories(
            "scout",
            {
                "query": "perovskite solar efficiency",
                "owner_id": "alice",
                "workspace_id": "ws_1",
                "document_scope": [{"sha256": "sha_solar"}],
            },
            store=store,
        )
        assert tel["memories_read"] == 1
        assert tel["memories_applied"] == 0


@pytest.mark.parametrize("sup_mode", ["pipeline", "hub", "hybrid_p2p"])
def test_v2_pr03_end_to_end_langgraph_page99_and_blank_page2_statuses(tmp_path, sup_mode):
    import fitz

    from core.graph import build_research_rag_graph

    pdf_p = tmp_path / f"three_pages_{sup_mode}.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page 1 reports Transformer accuracy 94.2%.")
    doc.new_page()  # blank / unreadable page 2
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Page 3 reports latency 12ms.")
    doc.save(str(pdf_p))
    doc.close()

    graph = build_research_rag_graph(mode="cpu_min", supervisor_mode=sup_mode, auto_scout=False)
    for query, exp_status, expected_sub in [
        ("Chỉ tìm thông tin ở trang 99", "NOT_FOUND_IN_DOCUMENT", "99"),
        ("Only search page 99", "NOT_FOUND_IN_DOCUMENT", "99"),
        ("Chỉ tìm thông tin ở trang 2", "INSUFFICIENT_EVIDENCE", "ocr"),
        ("Only search page 2", "INSUFFICIENT_EVIDENCE", "ocr"),
    ]:
        res = graph.invoke({
            "query": query,
            "pdf_path": str(pdf_p),
            "pdf_paths": [str(pdf_p)],
            "messages": [],
            "reasoning_trace": [],
        })
        assert res.get("answer_status") == exp_status
        assert res.get("retrieved_docs") == []
        assert expected_sub in str(res.get("answer") or "").lower()


def test_v2_pr03_merge_role_outputs_doc_lock_stale_units_narrow_disjoint_and_checkpoint_obj(tmp_path):
    from core.agent_executor import _merge_role_outputs
    from core.agent_protocol import AgentResult, AgentTask
    from core.db import _json_safe_snapshot
    from core.retrieval_scope import RetrievalScope

    # 1. Strict page scope A:p5 filters retrieved_docs, seen_chunks, AND stale source_units even with no new Reader units
    scope_a5 = RetrievalScope(
        document_ids={"docA"},
        document_hashes={"sha_a"},
        allowed_pages={"sha256:sha_a": {5}},
        requested_pages=[5],
        strict_page_scope=True,
        scope_valid=True,
    )
    a5 = {"id": "a5", "doc_id": "docA", "document_sha256": "sha_a", "page_no": 5, "text": "A5"}
    a1 = {"id": "a1", "doc_id": "docA", "document_sha256": "sha_a", "page_no": 1, "text": "A1"}
    b1 = {"id": "b1", "doc_id": "docB", "document_sha256": "sha_b", "page_no": 1, "text": "B1"}
    t_ret = AgentTask(role="retrieval", objective="fetch", sender="supervisor")
    merged = _merge_role_outputs(
        {"retrieval_scope": scope_a5.to_state_dict(), "seen_chunks": [a1, b1], "source_units": [a1, b1]},
        [(t_ret, {"retrieved_docs": [a5, a1, b1], "seen_chunks": [a5, a1, b1]})],
        round_index=0,
    )
    assert [d["id"] for d in merged["retrieved_docs"]] == ["a5"]
    assert [d["id"] for d in merged["seen_chunks"]] == ["a5"]
    assert merged.get("source_units") == []

    # 2. Doc-only lock (PDF A, strict_page_scope=False) STILL filters out PDF B!
    scope_doc_a = RetrievalScope(document_ids={"docA"}, document_hashes={"sha_a"}, strict_page_scope=False, scope_valid=True)
    merged_doc = _merge_role_outputs(
        {"retrieval_scope": scope_doc_a.to_state_dict(), "source_units": [a1, b1]},
        [(t_ret, {"retrieved_docs": [a1, b1], "seen_chunks": [a1, b1]})],
        round_index=0,
    )
    assert [d["id"] for d in merged_doc["retrieved_docs"]] == ["a1"]
    assert [d["id"] for d in merged_doc["seen_chunks"]] == ["a1"]
    assert [d["id"] for d in merged_doc["source_units"]] == ["a1"]

    # 3. Disjoint document_hashes narrow() MUST produce invalid scope rejecting doc C!
    narrowed = RetrievalScope(document_hashes={"sha_a"}).narrow(RetrievalScope(document_hashes={"sha_b"}))
    assert narrowed.scope_valid is False
    assert narrowed.scope_error_code == "disjoint_document_scope"
    assert narrowed.matches({"document_sha256": "sha_c", "page_no": 1}) is False

    # 4. Raw RetrievalScope passed to `_json_safe_snapshot` serializes as structured JSON dict (NOT `default=str`!)
    raw_snap = json.loads(_json_safe_snapshot({"retrieval_scope": scope_a5}))
    assert isinstance(raw_snap["retrieval_scope"], dict)
    assert raw_snap["retrieval_scope"]["allowed_pages"] == {"sha256:sha_a": [5]}


def test_v2_pr04_in_table_aligned_fractions_and_wide_cell_fraction_preserved(tmp_path):
    import fitz

    from core.pdf_ingest import extract_page_equations_2d

    pdf_p = tmp_path / "in_table_fractions.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=600, height=500)
    pg.draw_rect(fitz.Rect(50, 50, 450, 320), color=(0, 0, 0), width=1.0)
    # Two aligned 36pt fractions in the same column
    pg.insert_text((124, 106), "a + b", fontsize=10)
    pg.draw_line((120, 110), (156, 110), color=(0, 0, 0), width=0.8)
    pg.insert_text((134, 121), "c", fontsize=10)
    pg.insert_text((124, 166), "c + d", fontsize=10)
    pg.draw_line((120, 170), (156, 170), color=(0, 0, 0), width=0.8)
    pg.insert_text((134, 181), "e", fontsize=10)
    # Wide 70pt fraction inside 140pt cell
    pg.insert_text((246, 236), "x + y + z", fontsize=10)
    pg.draw_line((240, 240), (310, 240), color=(0, 0, 0), width=0.8)
    pg.insert_text((262, 251), "n - 1", fontsize=10)
    doc.save(str(pdf_p))
    doc.close()

    with fitz.open(str(pdf_p)) as d2:
        eqs = extract_page_equations_2d(
            d2[0],
            page_no=1,
            doc_title="in_table_fractions",
            doc_sha256="sha_tbl",
            resolved=str(pdf_p),
            section_title="Table 1",
            table_bboxes=[[50, 50, 450, 320]],
        )
    latex_set = {e["latex"] for e in eqs}
    assert r"\frac{a + b}{c}" in latex_set
    assert r"\frac{c + d}{e}" in latex_set
    assert r"\frac{x + y + z}{n - 1}" in latex_set


def test_v2_pr02_health_verify_fails_closed_when_token_unset_and_critic_accepts_both_context_fields(monkeypatch):
    from fastapi.testclient import TestClient

    import modal_deploy.modal_server as ms

    monkeypatch.delenv("REMOTE_INFERENCE_TOKEN", raising=False)
    gw = _MockGateway(embed_dim=4096)
    embed_called = {"n": 0}
    orig_embed = gw._embed_remote

    def _counting_embed(*a, **kw):
        embed_called["n"] += 1
        return orig_embed(*a, **kw)

    gw._embed_remote = _counting_embed
    tc = TestClient(ms.build_specialist_fastapi_app(gw))

    assert tc.get("/health").status_code == 200
    r_ver = tc.get("/health?verify=true")
    assert r_ver.status_code == 503
    assert embed_called["n"] == 0

    # Verify /api/summarize/critic includes evidence for BOTH `context` and legacy `evidence_text`
    prompts_seen: list[str] = []
    orig_gen = gw._generate_qwen_text

    def _cap_gen(prompt, **kw):
        prompts_seen.append(prompt)
        return orig_gen(prompt, **kw)

    gw._generate_qwen_text = _cap_gen
    r1 = tc.post("/api/summarize/critic", json={"query": "q", "answer": "a", "context": "CTX_TOKEN_1"})
    r2 = tc.post("/api/summarize/critic", json={"query": "q", "answer": "a", "evidence_text": "CTX_TOKEN_2"})
    assert r1.status_code == 200 and r2.status_code == 200
    assert "CTX_TOKEN_1" in prompts_seen[0]
    assert "CTX_TOKEN_2" in prompts_seen[1]


def test_v2_pr05_live_benchmark_keeps_safe_cap_on_health_503_and_gemini_defaults_aligned(monkeypatch):
    from core.config import Settings
    from eval import benchmark_reranker_matrix as brm

    # 1. Gemini defaults aligned across config.py, .env.example, modal_web.py, setup_secrets.ps1
    monkeypatch.delenv("DEFAULT_LLM_MODEL", raising=False)
    monkeypatch.delenv("FALLBACK_LLM_MODEL", raising=False)
    s = Settings()
    assert s.DEFAULT_LLM_MODEL == "gemini-2.5-flash"
    assert s.FALLBACK_LLM_MODEL == "gemini-2.5-flash-lite"

    # 2. Live benchmark when /health returns 503 and /api/rerank rejects >15 candidates must NOT send 30 -> 422
    rerank_sizes: list[int] = []
    rev = "b" * 40

    def fake_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(503, text="Gateway warming up")
        body = json.loads(req.content)
        if req.url.path == "/api/embed":
            texts = body.get("texts") or []
            return httpx.Response(200, json={"model": "Qwen/Qwen3-Embedding-8B", "revision": rev, "dimension": 1024, "embeddings": [[1.0] + [0.0] * 1023 for _ in texts]})
        if req.url.path == "/api/rerank":
            cands = body.get("candidates") or []
            rerank_sizes.append(len(cands))
            if len(cands) > 15:
                return httpx.Response(422, json={"detail": "max 15 candidates"})
            scores = [round(0.9 - i * 0.01, 4) for i in range(len(cands))]
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-Reranker-4B",
                    "revision": rev,
                    "effective_max_tokens": 512,
                    "scores": scores,
                    "ranked_indices": list(range(len(cands))),
                },
            )
        return httpx.Response(404)

    orig_client = httpx.Client
    monkeypatch.setattr(
        brm.httpx,
        "Client",
        lambda *a, **kw: orig_client(transport=httpx.MockTransport(fake_handler)),
    )
    rep = brm.run_reranker_benchmark_matrix(mode="live", remote_url="https://cap15-live.invalid", token="t")
    assert rerank_sizes and max(rerank_sizes) <= 15
    by_cfg = {r.get("config") or r.get("name"): r for r in rep["reranker_matrix"]}
    for cname in ("C", "D", "E"):
        assert by_cfg[cname]["status"] == "not_measurable_exceeds_worker_cap"


def test_v2_pr06_concurrent_singleflight_failed_503_and_small_doc_sqlite_persistence(tmp_path):
    import concurrent.futures
    import threading
    import time

    from agents.agent1_retrieval.tools.semantic_pipeline import enhance_with_dense_and_rerank
    from agents.agent1_retrieval.tools.vector_index import PersistentVectorIndex, VectorIndexState
    from core.config import RunConfig, use_run_config

    rev = "c" * 40
    idx = PersistentVectorIndex(db_path=str(tmp_path / "vec_sf.db"))
    lock = threading.Lock()
    sent_passages: list[str] = []
    sent_queries: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        texts = body.get("texts") or []
        if body.get("input_type") == "passage":
            time.sleep(0.04)
            with lock:
                sent_passages.extend(texts)
        else:
            with lock:
                sent_queries.extend(texts)
        return httpx.Response(
            200,
            json={"model": "Qwen/Qwen3-Embedding-8B", "revision": rev, "dimension": 1024, "embeddings": [[1.0] + [0.0] * 1023 for _ in texts]},
        )

    passages = [
        {"id": f"c{i}", "doc_id": "docA", "document_sha256": "sha_sf64", "page_no": 1, "text": f"Passage text {i}"}
        for i in range(64)
    ]

    def _run_one(qi: int):
        with httpx.Client(transport=httpx.MockTransport(handler)) as hc:
            return idx.rank_full_document_pool(
                f"query {qi}", passages, top_k=5, client=hc, url="https://emb.invalid", model="Qwen/Qwen3-Embedding-8B", timeout=30.0
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_run_one, 1)
        f2 = ex.submit(_run_one, 2)
        f1.result()
        f2.result()
    assert len(sent_queries) == 2
    assert len(sent_passages) == 64

    # Batch-1 HTTP 503 MUST record VectorIndexState.FAILED
    def fail503(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if body.get("input_type") == "query":
            return httpx.Response(200, json={"model": "Qwen/Qwen3-Embedding-8B", "revision": rev, "dimension": 1024, "embeddings": [[1.0] + [0.0] * 1023]})
        return httpx.Response(503, text="Unavailable")

    fail_passages = [{"id": f"f{i}", "doc_id": "docF", "document_sha256": "sha_err503", "page_no": 1, "text": f"Fail {i}"} for i in range(20)]
    with pytest.raises(Exception):
        with httpx.Client(transport=httpx.MockTransport(fail503)) as hc:
            idx.rank_full_document_pool("qf", fail_passages, top_k=5, client=hc, url="https://emb.invalid", model="Qwen/Qwen3-Embedding-8B", timeout=30.0)
    st = idx.get_status("sha_err503")
    assert st and st[0]["state"] == VectorIndexState.FAILED.value

    # Small 20-chunk PDF (<48) MUST persist READY in SQLite when PERSISTENT_VECTOR_INDEX_ENABLED=True
    small_pool = [
        {"id": f"sm{i}", "doc_id": "docS", "document_sha256": "sha_small20", "page_no": 1, "text": f"Small chunk {i} value 8{i}%"}
        for i in range(20)
    ]
    cfg = RunConfig.capture(remote_inference_url="https://emb.invalid").with_overrides(
        INDEX_DIR=str(tmp_path), PERSISTENT_VECTOR_INDEX_ENABLED=True, EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B", REMOTE_TIMEOUT_SECONDS=30
    )
    with use_run_config(cfg), httpx.Client(transport=httpx.MockTransport(handler)) as hc:
        enhance_with_dense_and_rerank(
            query="small chunk value", sparse_docs=small_pool[:5], active_pool=small_pool,
            http_client=hc, top_k=5, enable_kaggle_dense=True, enable_gemini_dense=False, enable_rerank=False,
        )
    sm_rows = PersistentVectorIndex(db_path=str(tmp_path / "vector_index.db")).get_status("sha_small20")
    assert sm_rows and sm_rows[0]["state"] == VectorIndexState.READY.value and sm_rows[0]["total_chunks"] == 20


def test_v2_pr09_strict_cross_page_stitch_rejects_reversed_valueless_and_ablation_true_modes():
    from eval.ablation_benchmark import run_ablation_benchmark
    from eval.benchmark_document_intelligence import compute_cross_page_stitch_accuracy

    # Adversarial reversed single-column table (30 rows '29'..'0', no value columns) MUST score 0.0!
    adv_single = [
        {
            "page_no": p,
            "table_metadata": {
                "logical_table_id": "t1",
                "spanned_pages": [1, 2, 3],
                "raw_data_rows": [[str(29 - ((p - 1) * 10 + i))] for i in range(10)],
            },
        }
        for p in (1, 2, 3)
    ]
    assert compute_cross_page_stitch_accuracy(adv_single, expected_pages=[1, 2, 3], expected_row_count=30) == 0.0

    # Reversed multi-column rows MUST ALSO score 0.0!
    adv_rev = [
        {
            "page_no": p,
            "table_metadata": {
                "logical_table_id": "t1",
                "spanned_pages": [1, 2, 3],
                "raw_data_rows": [[f"Model-{30 - ((p - 1) * 10 + i):02d}", "80.0", "12.0"] for i in range(10)],
            },
        }
        for p in (1, 2, 3)
    ]
    assert compute_cross_page_stitch_accuracy(adv_rev, expected_pages=[1, 2, 3], expected_row_count=30) == 0.0

    # Verify true dense_only, true LangGraph multi-agent modes, organic memory lift, and None offline USD cost
    rep = run_ablation_benchmark(
        mode="local",
        split="holdout_test",
        experiments=["bm25_only", "dense_only", "multi_agent_pipeline", "multi_agent_hub", "multi_agent_memory"],
        include_document_extraction=False,
    )
    exps = rep["experiments"]
    assert "bm25_only" in exps["bm25_only"]["strategy_counts"]
    assert "dense_only" in exps["dense_only"]["strategy_counts"]
    assert "hybrid" not in exps["dense_only"]["strategy_counts"]
    assert exps["multi_agent_pipeline"]["uses_real_langgraph"] is True
    assert exps["multi_agent_pipeline"]["hub_dispatch_steps"] == 0
    assert exps["multi_agent_hub"]["uses_real_langgraph"] is True
    assert exps["multi_agent_hub"]["hub_dispatch_steps"] > 0
    assert exps["multi_agent_memory"]["fact_checker_memories_applied"] >= 1
    assert exps["multi_agent_memory"]["end_to_end_task_success"] > exps["multi_agent_hub"]["end_to_end_task_success"]
    for m in exps.values():
        assert m["cost_per_correct_answer_usd"] is None
        assert m["cost_measurement_status"] == "unmeasured_offline_no_llm"


def test_v2_pr08_gpumax_embedding_url_hybrid_local_only_zero_gw_and_reupload_invalidation(tmp_path, monkeypatch):
    import core.db as db_mod
    import core.memory_store as ms_mod
    from agents.agent1_retrieval.tools.vector_index import PersistentVectorIndex, VectorIndexState
    from core.agent_memory import AgentMemory
    from core.config import RunConfig, use_run_config
    from core.memory_store import AgentMemoryStore
    from core.schemas import VerificationStatus
    from modes.gpu_max.retrieval import GPUMaxRetrievalAgent
    from modes.hybrid.retrieval import HybridRetrievalAgent
    import utils.llm_client as llm_mod

    # 1. Re-uploading an overwritten PDF via `db.save_document` invalidates old VectorIndex & AgentMemory
    vec_idx = PersistentVectorIndex(db_path=str(tmp_path / "reupload_vec.db"))
    mem_store = AgentMemoryStore(db_path=str(tmp_path / "reupload_mem.db"))
    monkeypatch.setattr(ms_mod, "get_memory_store", lambda: mem_store)
    monkeypatch.setattr(
        "agents.agent1_retrieval.tools.vector_index.get_persistent_vector_index",
        lambda: vec_idx,
    )
    vec_idx.set_status(
        document_sha256="sha_old_v1",
        parser_ver="v1",
        preprocess_hash="p1",
        model_id="Qwen/Qwen3-Embedding-8B",
        model_revision="a" * 40,
        dimension=1024,
        state=VectorIndexState.READY,
        total_chunks=5,
        indexed_chunks=5,
    )
    ok_save, _ = mem_store.save(
        AgentMemory(
            agent_id="fact_checker",
            source_agent_id="fact_checker",
            source_run_id="r1",
            owner_id="alice",
            workspace_id="ws1",
            session_id="s1",
            memory_tier="semantic",
            memory_type="fact_disambiguation",
            document_hashes=["sha_old_v1"],
            evidence_ids=["ev1"],
            evidence_hashes=["eh1"],
            content="Old PDF fact 88.0%",
            confidence=0.95,
            verification_status=VerificationStatus.SUPPORTED.value,
        ),
        write_context={"evidence_is_valid": True, "document_scope_is_valid": True, "evidence_verified": True},
    )
    assert ok_save

    test_db = tmp_path / "ws_reupload.db"
    monkeypatch.setattr(db_mod, "DB_PATH", str(test_db))
    db_mod.init_db()
    p_file = tmp_path / "report.pdf"
    p_file.write_bytes(b"%PDF-1.4 v1")
    db_mod.save_document("doc_same", "report.pdf", str(p_file), 10, "pdf", metadata={"sha256": "sha_old_v1"}, owner_id="alice")
    # Re-upload with new SHA!
    db_mod.save_document("doc_same", "report.pdf", str(p_file), 12, "pdf", metadata={"sha256": "sha_new_v2"}, owner_id="alice")
    assert vec_idx.get_status("sha_old_v1") == []
    assert mem_store.query_scoped(agent_id="fact_checker", owner_id="alice", workspace_id="ws1", active_document_hashes=["sha_old_v1"]) == []

    # 2. GPUMaxRetrievalAgent uses REMOTE_EMBEDDING_URL even when REMOTE_INFERENCE_URL is empty
    pdf_p = _make_multipage_pdf(tmp_path / "gpu_max_emb.pdf", ["Page 1 accuracy is 93.4%."])
    embed_hits: list[str] = []
    gw_hits: list[str] = []
    rev = "d" * 40

    def route_http(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if "gw-isolated.invalid" in u:
            gw_hits.append(u)
            return httpx.Response(503)
        embed_hits.append(u)
        if req.url.path == "/health":
            return httpx.Response(200, json={"ready": True, "role": "embedding_worker", "capabilities": {"embedding": True, "reranker": False}, "worker_capabilities": {"embedding_dimension": 1024, "max_embedding_batch": 32}})
        body = json.loads(req.content)
        texts = body.get("texts") or []
        return httpx.Response(200, json={"model": "Qwen/Qwen3-Embedding-8B", "revision": rev, "dimension": 1024, "embeddings": [[1.0] + [0.0] * 1023 for _ in texts]})

    cfg_gmax = RunConfig.capture(remote_inference_url="", remote_embedding_url="https://emb-isolated.invalid").with_overrides(
        EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
        GPU_MAX_DENSE_ENABLED=True,
        GPU_MAX_RERANK_ENABLED=False,
        PERSISTENT_VECTOR_INDEX_ENABLED=False,
        HYBRID_PROVIDER_PROFILE="local_only",
    )
    with use_run_config(cfg_gmax), httpx.Client(transport=httpx.MockTransport(route_http)) as hc:
        monkeypatch.setattr(llm_mod.llm_client, "http_client", hc)
        ag_gm = GPUMaxRetrievalAgent()
        out_gm = ag_gm.run({"query": "accuracy", "pdf_path": str(pdf_p), "pdf_paths": [str(pdf_p)]})
        assert out_gm["retrieved_docs"]
        assert any("/api/embed" in u for u in embed_hits)

        # 3. HybridRetrievalAgent standalone planner with local_only + REMOTE_EMBEDDING_URL + enable_rerank=False -> ZERO GW calls!
        gw_hits.clear()
        cfg_hyb = RunConfig.capture(
            remote_inference_url="https://gw-isolated.invalid",
            remote_embedding_url="https://emb-isolated.invalid",
        ).with_overrides(
            EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
            HYBRID_DENSE_ENABLED=True,
            HYBRID_RERANK_ENABLED=False,
            HYBRID_PROVIDER_PROFILE="local_only",
            PERSISTENT_VECTOR_INDEX_ENABLED=False,
        )
        with use_run_config(cfg_hyb):
            monkeypatch.setattr(
                "modes.hybrid.retrieval.probe_embedding_capabilities",
                lambda url="": {"online": True, "url": url},
            )
            ag_hyb = HybridRetrievalAgent()
            ag_hyb.enable_rerank = False
            out_hyb = ag_hyb.run({"query": "accuracy", "pdf_path": str(pdf_p), "pdf_paths": [str(pdf_p)]})
            assert out_hyb["retrieved_docs"]
            assert gw_hits == [], f"Gateway was woken unexpectedly: {gw_hits}"


# =====================================================================
# Review v3 Strict Hardening Regression Tests (All 8 Findings Covered)
# =====================================================================


@pytest.mark.parametrize("sup_mode", ["pipeline", "hub", "hybrid_p2p"])
def test_v3_pr03_parallel_multi_pdf_mixed_blank_page2_and_short_pdf_skips_reader(tmp_path, sup_mode):
    import hashlib
    import fitz
    from core.config import RunConfig, use_run_config
    from core.graph import build_research_rag_graph

    def _mk(p, pages):
        with fitz.open() as d:
            for txt in pages:
                pg = d.new_page()
                if txt:
                    pg.insert_text((35, 80), txt)
            d.save(str(p))
        return hashlib.sha256(p.read_bytes()).hexdigest()

    p1 = tmp_path / f"one_{sup_mode}.pdf"
    p2 = tmp_path / f"two_{sup_mode}.pdf"
    s1 = _mk(p1, ["Validation set solar efficiency 23%.", "", "Test set solar efficiency 24%."])
    s2 = _mk(p2, ["Single page PDF only."])
    scope = [{"id": "one", "path": str(p1), "sha256": s1}, {"id": "two", "path": str(p2), "sha256": s2}]
    cfg = RunConfig.capture(corpus_path=str(tmp_path / "empty.jsonl")).with_overrides(
        SUPERVISOR_MODE=sup_mode, AGENT_MEMORY_ENABLED=False
    )
    with use_run_config(cfg):
        g = build_research_rag_graph(
            mode="cpu_max", supervisor_mode=sup_mode, auto_scout=False, parallel_retrieval=True, run_config=cfg
        )
        st = g.invoke({
            "query": "Chỉ tìm thông tin ở trang 2",
            "pdf_path": str(p1),
            "pdf_paths": [str(p1), str(p2)],
            "document_scope": scope,
            "max_reflection_loops": 0,
        })
    assert st["answer_status"] == "INSUFFICIENT_EVIDENCE"
    assert st["retrieval_scope"]["scope_valid"] is False
    assert st.get("retrieved_docs") == []
    assert not any(
        isinstance(e, dict) and "reading_completed" in str(e.get("action") or "")
        for e in (st.get("reasoning_trace") or [])
    )


def test_v3_pr03_root_doc_boundary_survives_hybrid_retrieval_and_parallel_merge():
    from agents.agent1_retrieval.tools.bm25 import SimpleBM25
    from agents.agent1_retrieval.tools.hybrid_pipeline import HybridRetrievalConfig, run_unified_hybrid_retrieval
    from core.retrieval_scope import (
        RetrievalScope,
        build_root_retrieval_scope_from_state,
        merge_parallel_retrieval_scopes,
    )

    first, second = "a" * 64, "b" * 64
    pool = [
        {"id": "a", "doc_id": "pdfA", "page_no": 1, "document_sha256": first, "text": "Internal wheat production"},
        {"id": "b", "doc_id": "pdfB", "page_no": 1, "document_sha256": second, "text": "Detailed stratified Cox comparison"},
    ]
    root = build_root_retrieval_scope_from_state({"document_scope": [{"sha256": first}]}, query="stratified Cox comparison")
    bm = SimpleBM25()
    bm.fit(pool)
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))) as hc:
        res = run_unified_hybrid_retrieval(
            query="stratified Cox comparison", effective_query="stratified Cox comparison",
            sub_queries=["stratified Cox comparison"], required_entities=[],
            active_fts=None, active_bm25=bm, active_pool=pool, pdf_paths=[], seen_chunks=[],
            retry_count=0, focused=False, http_client=hc, existing_scope=root.to_state_dict(),
            config=HybridRetrievalConfig(alpha=0.5, top_k=5, enable_kaggle_dense=False, enable_gemini_dense=False, enable_rerank=False),
        )
    assert "pdfB" not in [c["doc_id"] for c in res.retrieved_docs]

    # Merging invalid branch scopes under a doc-only root scope MUST preserve `scope_valid=False`
    doc_root = RetrievalScope(document_hashes={first, second}, strict_page_scope=False, scope_valid=True)
    b_p99 = RetrievalScope(document_hashes={first}, requested_pages=[99], strict_page_scope=True, scope_valid=False, scope_error_code="page_out_of_range")
    b_ocr = RetrievalScope(document_hashes={second}, requested_pages=[2], strict_page_scope=True, scope_valid=False, scope_error_code="page_ocr_failed")
    merged_inv = merge_parallel_retrieval_scopes(doc_root, [b_p99, b_ocr])
    assert merged_inv is not None and merged_inv.scope_valid is False
    assert merged_inv.scope_error_code == "page_ocr_failed"

    # Merging page-5 narrowed branches under a doc-only root scope MUST preserve `strict_page_scope=True`
    b_p5 = RetrievalScope(document_hashes={first}, allowed_pages={f"sha256:{first}": {5}}, requested_pages=[5], strict_page_scope=True, scope_valid=True)
    merged_p5 = merge_parallel_retrieval_scopes(doc_root, [b_p5, b_p5])
    assert merged_p5 is not None and merged_p5.strict_page_scope is True
    assert not merged_p5.matches({"document_sha256": first, "page_no": 1})
    assert merged_p5.matches({"document_sha256": first, "page_no": 5})


@pytest.mark.parametrize("case", ["valid", "page", "doc", "unit_hash", "number", "span_sha", "duplicate"])
def test_v3_pr07_memory_write_gate_matches_citation_audit_strictly(case, tmp_path):
    from core.citation_audit import audit_claim_citations
    from core.config import RunConfig, use_run_config
    from core.memory_retriever import inject_role_memories, record_verified_role_memories
    from core.memory_store import AgentMemoryStore
    from core.schemas import VerificationStatus
    from core.state import compute_context_hash

    store = AgentMemoryStore(db_path=str(tmp_path / f"mem_{case}.db"))
    sha = "a" * 64
    text = "Validation accuracy was 91.2%."
    claim = text if case != "number" else text.replace("91.2%", "99.9%")
    unit = {
        "id": "u1", "doc_id": "A", "page_no": 1, "document_sha256": sha, "text": text,
        "context_hash": compute_context_hash(text, "A", 1) if case != "unit_hash" else "broken",
    }
    doc, page = ("Z" if case == "doc" else "A"), (7 if case == "page" else 1)
    span = {
        "id": "e1", "source_unit_id": "u1", "doc_id": doc, "page_no": page,
        "document_sha256": sha if case != "span_sha" else "b" * 64,
        "quote": text, "context_hash": compute_context_hash(text, doc, page),
    }
    state = {
        "query": "What was the validation accuracy?", "owner_id": "alice", "workspace_id": "ws1",
        "document_scope": [{"sha256": sha}], "source_units": [unit],
        "evidence_spans": [span] * (2 if case == "duplicate" else 1),
    }
    update = {
        "verified_claims": [{"id": "c1", "claim": claim, "status": "support", "confidence": 0.99, "evidence_ids": ["e1"]}],
        "verification_status": VerificationStatus.SUPPORTED.value,
    }
    assert (audit_claim_citations({**state, **update})["claims"]["c1"]["status"] == "verified") == (case == "valid")
    with use_run_config(RunConfig.capture().with_overrides(AGENT_MEMORY_ENABLED=True)):
        writes = record_verified_role_memories("fact_checker", state, update, store=store)
        _, info = inject_role_memories("fact_checker", state, store=store)
    assert (len(writes), info["memories_read"]) == ((1, 1) if case == "valid" else (0, 0))


@pytest.mark.parametrize("reading", ["35.3%", "99.9%", ""])
def test_v3_pr04_vision_preserves_verbatim_text_and_conflict_verified_count(reading, tmp_path, monkeypatch):
    import hashlib
    from agents.agent2_reader.tools.reader_pipeline import build_source_units_from_docs
    from core.citation_audit import audit_claim_citations
    from core.config import RunConfig, use_run_config
    import core.figure_qa as fqa
    from core.state import compute_context_hash

    text = "Solar panel yield reached 35.3%."
    pdf_p = _make_multipage_pdf(tmp_path / f"vis_{reading or 'none'}.pdf", [text])
    sha = hashlib.sha256(pdf_p.read_bytes()).hexdigest()
    chunk = {
        "id": "d1", "doc_id": "d", "page_no": 1, "text": text, "source_path": str(pdf_p),
        "bbox": [10, 10, 250, 200], "unit_type": "chart", "needs_vision_verification": True,
        "extraction_method": "chart_line_structured", "document_sha256": sha,
        "chart_metadata": {"needs_vision_verification": True},
    }
    u = build_source_units_from_docs([chunk])[0][0].to_dict()

    def _audit(unit):
        span = {"id": "e1", "source_unit_id": unit["id"], "doc_id": unit["doc_id"], "page_no": unit["page_no"],
                "quote": text, "context_hash": compute_context_hash(text, unit["doc_id"], unit["page_no"])}
        claim = {"id": "c1", "claim": text, "confidence": 0.99, "status": "support", "evidence_ids": ["e1"]}
        return audit_claim_citations({"query": "Solar panel yield?", "source_units": [unit], "evidence_spans": [span], "verified_claims": [claim]})["claims"]["c1"]["status"]

    assert _audit(u) == "verified"
    reply = {"text": f"Solar panel yield reached {reading}." if reading else "", "method": "vision" if reading else "unavailable"}
    monkeypatch.setattr(fqa, "read_figure", lambda *a, **kw: reply)
    with use_run_config(RunConfig.capture().with_overrides(FIGURE_VISION_PROVIDER="ollama")):
        out = fqa.verify_flagged_visual_units({"query": "Solar panel yield?", "pdf_path": str(pdf_p)}, {"source_units": [u]}, "hybrid")
    assert out["reasoning_trace"][-1]["verified_count"] == int(reading == "35.3%")
    assert _audit(out["source_units"][0]) == "verified"


def test_v3_pr05_pr06_pr07_pr09_outage_subset_resume_and_external_metrics(tmp_path, monkeypatch):
    import asyncio
    from unittest.mock import patch

    from agents.agent1_retrieval.tools import vector_index as vi
    from agents.agent1_retrieval.tools.bm25 import SimpleBM25
    from agents.agent1_retrieval.tools.hybrid_pipeline import HybridRetrievalConfig, run_unified_hybrid_retrieval
    from api.research_runs import ResearchRequest, ResearchRunService
    from core import db, graph
    from core.config import RunConfig, use_run_config
    from eval import ablation_benchmark as ab
    from eval import benchmark_reranker_matrix as brm

    # 1. PR-05: complete 503 outage -> recommended_config MUST be None
    real_client = httpx.Client
    with monkeypatch.context() as mp:
        mp.setattr(brm.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(lambda req: httpx.Response(503)), **kw))
        outage_rep = brm.run_reranker_benchmark_matrix(mode="live", remote_url="https://outage.invalid")
    assert outage_rep["recommended_config"] is None

    # 2. PR-06: single-page query on 64-chunk doc MUST NOT mark READY 1/1
    sha = "e" * 64
    idx = vi.PersistentVectorIndex(db_path=tmp_path / "subset_idx.db")
    monkeypatch.setattr(vi, "get_persistent_vector_index", lambda: idx)
    pool = [{"id": f"c{i}", "doc_id": "x", "document_sha256": sha, "text": f"chunk {i}", "page_no": i + 1} for i in range(64)]
    bm = SimpleBM25()
    bm.fit(pool)

    def _emb_ok(req):
        n = len(json.loads(req.content)["texts"])
        return httpx.Response(200, json={"model": "Qwen/Qwen3-Embedding-8B", "dimension": 1024, "revision": "f" * 40, "embeddings": [[1.0] + [0.0] * 1023] * n})

    cfg_idx = RunConfig.capture(remote_inference_url="https://vec.invalid", remote_embedding_url="https://vec.invalid").with_overrides(
        PERSISTENT_VECTOR_INDEX_ENABLED=True, EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B"
    )
    with real_client(transport=httpx.MockTransport(_emb_ok)) as hc, use_run_config(cfg_idx):
        res_p5 = run_unified_hybrid_retrieval(
            query="find page 5", effective_query="find page 5", sub_queries=["find page 5"], required_entities=[],
            active_fts=None, active_bm25=bm, active_pool=pool, pdf_paths=[], seen_chunks=[],
            retry_count=0, focused=False, http_client=hc,
            config=HybridRetrievalConfig(alpha=0.5, top_k=5, enable_kaggle_dense=True, enable_gemini_dense=False, enable_rerank=False),
        )
    assert res_p5.dense_trace["status"] == "used" and res_p5.retrieved_docs[0]["page_no"] == 5
    for row in idx.get_status(sha):
        if row["state"] == "READY":
            assert row["indexed_chunks"] == len(pool)

    # 3. PR-07: resume preserves owner_id & session_id in SQLite and checkpoint state
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "resume_owner.db"))
    db.init_db()
    p_met = _make_multipage_pdf(tmp_path / "metrics.pdf", ["Transformer (big) achieves 28.4 BLEU on WMT 2014."])
    svc = ResearchRunService()
    cfg_res = RunConfig.capture(corpus_path=str(tmp_path / "empty.jsonl")).with_overrides(
        EXECUTION_MODE="cpu_min", SUPERVISOR_MODE="hub", AGENT_MEMORY_ENABLED=False
    )
    req_orig = ResearchRequest(
        query="What BLEU score does Transformer (big) achieve?",
        owner_id="alice", workspace_id="ws_2", session_id="conversation_7",
        config=cfg_res, mode="cpu_min", pdf_path=str(p_met), auto_scout=False,
        parallel_retrieval=False, supervisor_mode="hub", max_reflection_loops=1,
    )
    orig_runners = graph.get_agent_runners

    async def _run_resume():
        with patch.object(graph, "get_agent_runners", lambda m: {**orig_runners(m), "reader": lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop"))}):
            r1 = await (await svc.start(req_orig)).result()
        assert r1.record["status"] == "failed"
        r2 = await (await svc.resume(r1.record["id"], config=cfg_res, mode="cpu_min")).result()
        assert r2.record["status"] == "completed"
        assert db.get_run(r2.record["id"], owner_id="alice") is not None
        assert db.get_run(r2.record["id"], owner_id="bob") is None
        ckpt_st = db.get_latest_run_checkpoint(r2.record["id"])["state"]
        assert ckpt_st.get("session_id") == "conversation_7"
        assert ckpt_st.get("owner_id") == "alice"

    asyncio.run(_run_resume())

    # 4. PR-09: external PDFs filename lock, nonexistent doc lock, unanswerable failure, no fake extraction scores, true Recall@10
    ext_dir = tmp_path / "ext_pdfs"
    ext_dir.mkdir()
    _make_multipage_pdf(ext_dir / "alpha.pdf", ["Validation accuracy of alpha models was 77.4%."])
    _make_multipage_pdf(ext_dir / "beta.pdf", ["The stratified Cox analysis achieved 93.8% on beta."])
    qf = ext_dir / "q.json"
    qf.write_text("[]", encoding="utf-8")
    ext_corpus, _ = ab._load_external_pdf_dataset(str(ext_dir), str(qf))
    a_id, b_id = ext_corpus[0]["doc_id"], ext_corpus[-1]["doc_id"]
    qs = [
        {"id": "fname", "query": "What score did the stratified Cox analysis achieve?", "selected_docs": ["alpha.pdf"], "forbidden_doc_ids": [b_id], "answerable": False},
        {"id": "missing", "query": "What score did the stratified Cox analysis achieve?", "selected_docs": ["nonexistent.pdf"], "forbidden_doc_ids": [b_id], "answerable": False},
        {"id": "unans", "query": "What was the validation accuracy in Brazil?", "selected_docs": [a_id], "answerable": False},
    ]
    qf.write_text(json.dumps(qs), encoding="utf-8")
    ext_rep = ab.run_ablation_benchmark(pdf_dir=str(ext_dir), queries_file=str(qf), experiments=["bm25_only", "multi_agent_hub"])
    for exp_k in ("bm25_only", "multi_agent_hub"):
        assert ext_rep["experiments"][exp_k]["cross_pdf_leakage_count"] == 0
        assert all(ext_rep["experiments"][exp_k].get(m) is None for m in ("table_cell_f1", "chart_value_accuracy", "equation_recovery_rate"))
        unans_row = ext_rep["per_query_results"][exp_k][2]
        assert unans_row["refused"] or not unans_row["task_success"]

    # True Recall@10 on 12 relevant chunks <= 10/12
    rec_dir = tmp_path / "rec12"
    rec_dir.mkdir()
    _make_multipage_pdf(rec_dir / "solar.pdf", [f"Solar cell efficiency test group {i} reached {i + 12}%." for i in range(12)])
    qf12 = rec_dir / "q12.json"
    qf12.write_text("[]", encoding="utf-8")
    c12, _ = ab._load_external_pdf_dataset(str(rec_dir), str(qf12))
    g12 = list({c["id"] for c in c12})
    assert len(g12) == 12
    qf12.write_text(json.dumps([{"id": "q12", "query": "Solar cell efficiency test group", "gold_chunk_ids": g12}]), encoding="utf-8")
    r12 = ab.run_ablation_benchmark(pdf_dir=str(rec_dir), queries_file=str(qf12), experiments=["bm25_only"], include_document_extraction=False)
    assert r12["experiments"]["bm25_only"]["retrieval_recall_at_10"] <= round(10 / 12, 4)


def test_v3_mixed_polarity_clause_symmetry_preserves_faithful_and_rejects_inverted():
    from core.claim_semantics import check_sentence_entailment_guards

    src = "Table 3 (Validation Split): Accuracy reached 91.2% on validation split, not test split."
    ok_verbatim, _, _ = check_sentence_entailment_guards(src, src, qualitative_comparatives=False)
    assert ok_verbatim is True

    ok_faithful, _, _ = check_sentence_entailment_guards(
        "Table 3 reports 91.2% accuracy on the validation split, not the test split.",
        src,
        qualitative_comparatives=False,
    )
    assert ok_faithful is True

    ok_inverted, verdict_inv, reason_inv = check_sentence_entailment_guards(
        "Table 3 reports 91.2% accuracy on the test split, not the validation split.",
        src,
        qualitative_comparatives=False,
    )
    assert ok_inverted is False and verdict_inv == "CONTRADICT", (ok_inverted, verdict_inv, reason_inv)


# ==============================================================================
# EXTERNAL REVIEW V4 PERMANENT REGRESSIONS (PR-03, PR-05, PR-07, PR-09)
# ==============================================================================


@pytest.mark.parametrize("sup_mode", ["pipeline", "hub", "hybrid_p2p"])
@pytest.mark.parametrize("exec_mode", ["cpu_min", "cpu_max"])
def test_v4_pr03_comparison_plan_missing_blank_and_valid_pages_across_modes(tmp_path, sup_mode, exec_mode):
    import hashlib

    from core.config import RunConfig, use_run_config
    from core.graph import build_research_rag_graph

    files = [tmp_path / "comp_a.pdf", tmp_path / "comp_b.pdf"]
    scope = []
    for idx, p in enumerate(files):
        _make_multipage_pdf(
            p,
            [
                f"Validation accuracy in paper {idx + 1} was {60 + idx}%.",
                "",
                f"Final test result in paper {idx + 1} was {58 + idx}%.",
            ],
        )
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        scope.append({"id": p.stem, "path": str(p), "sha256": sha})

    cfg = RunConfig.capture(corpus_path=str(tmp_path / "empty.jsonl")).with_overrides(
        SUPERVISOR_MODE=sup_mode,
        AGENT_MEMORY_ENABLED=False,
    )
    with use_run_config(cfg):
        app = build_research_rag_graph(
            mode=exec_mode,
            supervisor_mode=sup_mode,
            auto_scout=False,
            parallel_retrieval=True,
            comparison_plan=True,
            run_config=cfg,
        )
        # 1. Missing page 99 -> NOT_FOUND_IN_DOCUMENT without KeyError
        st_99 = app.invoke({
            "query": "So sánh độ chính xác của hai bài báo ở trang 99.",
            "pdf_paths": [str(f) for f in files],
            "pdf_path": str(files[0]),
            "document_scope": scope,
        })
        assert st_99.get("answer_status") == "NOT_FOUND_IN_DOCUMENT"
        assert not st_99.get("retrieved_docs")

        # 2. Blank page 2 -> INSUFFICIENT_EVIDENCE without KeyError (also test parallel_retrieval=False on pipeline)
        app_seq = build_research_rag_graph(
            mode=exec_mode,
            supervisor_mode=sup_mode,
            auto_scout=False,
            parallel_retrieval=(sup_mode != "pipeline"),
            comparison_plan=True,
            run_config=cfg,
        )
        st_blank = app_seq.invoke({
            "query": "Compare the validation accuracy of both papers on page 2.",
            "pdf_paths": [str(f) for f in files],
            "pdf_path": str(files[0]),
            "document_scope": scope,
        })
        assert st_blank.get("answer_status") == "INSUFFICIENT_EVIDENCE"
        assert not st_blank.get("retrieved_docs")

        # 3. Valid page 1 comparison still works normally!
        if exec_mode == "cpu_min" and sup_mode == "pipeline":
            st_valid = app.invoke({
                "query": "Compare the validation accuracy of both papers on page 1.",
                "pdf_paths": [str(f) for f in files],
                "pdf_path": str(files[0]),
                "document_scope": scope,
            })
            assert len(st_valid.get("retrieved_docs") or []) >= 2
            assert all(int(d.get("page_no") or 0) == 1 for d in (st_valid.get("retrieved_docs") or []))


def test_v4_pr03_missing_sha_or_doc_id_blocked_by_document_scope():
    import httpx

    from agents.agent1_retrieval.tools.bm25 import SimpleBM25
    from agents.agent1_retrieval.tools.hybrid_pipeline import HybridRetrievalConfig, run_unified_hybrid_retrieval
    from core.retrieval_scope import RetrievalScope

    sha_a, sha_b = "a" * 64, "b" * 64
    for mode_case in ("missing_sha", "missing_doc_id", "missing_both"):
        pool = [
            {"id": "a", "doc_id": "pdfA", "page_no": 1, "document_sha256": sha_a, "text": "Internal wheat production"},
            {"id": "b", "doc_id": "pdfB", "page_no": 1, "document_sha256": sha_b, "text": "Detailed stratified Cox score"},
        ]
        if mode_case == "missing_sha":
            pool[1].pop("document_sha256")
            sc = RetrievalScope(document_hashes={sha_a})
        elif mode_case == "missing_doc_id":
            pool[1].pop("doc_id")
            sc = RetrievalScope(document_ids={"pdfA"})
        else:
            pool[1].pop("document_sha256")
            pool[1].pop("doc_id")
            sc = RetrievalScope(document_hashes={sha_a}, document_ids={"pdfA"})

        bm = SimpleBM25()
        bm.fit(pool)
        with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))) as hc:
            res = run_unified_hybrid_retrieval(
                query="stratified Cox score",
                effective_query="stratified Cox score",
                sub_queries=["stratified Cox score"],
                required_entities=[],
                active_fts=None,
                active_bm25=bm,
                active_pool=pool,
                pdf_paths=[],
                seen_chunks=[],
                retry_count=0,
                focused=False,
                http_client=hc,
                existing_scope=sc.to_state_dict(),
                config=HybridRetrievalConfig(
                    alpha=0.5, top_k=5, enable_kaggle_dense=False, enable_gemini_dense=False, enable_rerank=False
                ),
            )
        assert "b" not in [c["id"] for c in res.retrieved_docs], mode_case


def test_v4_pr07_crossed_claim_ids_and_bilingual_semantic_inversions_blocked(tmp_path):
    from core.citation_audit import audit_claim_citations
    from core.config import RunConfig, use_run_config
    from core.memory_retriever import record_verified_role_memories
    from core.memory_store import AgentMemoryStore
    from core.schemas import VerificationStatus
    from core.state import compute_context_hash

    sha = "a" * 64

    def _run_audit_and_mem(db_name: str, src_txt: str, claim_records: list[dict]):
        store = AgentMemoryStore(db_path=str(tmp_path / db_name))
        ch = compute_context_hash(src_txt, "A", 1)
        u = {"id": "u1", "doc_id": "A", "page_no": 1, "document_sha256": sha, "text": src_txt, "context_hash": ch}
        sp = {"id": "e1", "source_unit_id": "u1", "doc_id": "A", "page_no": 1, "document_sha256": sha, "quote": src_txt, "context_hash": ch}
        st = {"query": "Which metric improved?", "owner_id": "alice", "workspace_id": "ws1", "document_scope": [{"sha256": sha}], "source_units": [u], "evidence_spans": [sp]}
        upd = {
            "verified_claims": [{"status": "support", "confidence": 0.99, "evidence_ids": ["e1"], **c} for c in claim_records],
            "verification_status": VerificationStatus.SUPPORTED.value,
        }
        aud = audit_claim_citations({**st, **upd})["claims"]
        with use_run_config(RunConfig.capture().with_overrides(AGENT_MEMORY_ENABLED=True)):
            ids = record_verified_role_memories("fact_checker", st, upd, store=store)
        return aud, ids

    # 1. Crossed id vs claim_id MUST NOT persist rejected 99.9% claim
    aud_cross, ids_cross = _run_audit_and_mem(
        "crossed.db",
        "Validation accuracy was 91.2%.",
        [
            {"id": "c2", "claim_id": "c1", "claim": "Validation accuracy was 99.9%."},
            {"id": "c1", "claim_id": "c2", "claim": "Validation accuracy was 91.2%."},
        ],
    )
    assert ids_cross == [], (aud_cross, ids_cross)

    # 2. English & Vietnamese semantic/value inversions MUST fail CitationAudit and save 0 memories
    cases = [
        ("m1", "The model improved accuracy, but did not improve recall.", "The model improved accuracy, but did not improve recall.", True),
        ("m2", "The model improved accuracy, but did not improve recall.", "The model improved recall, but did not improve accuracy.", False),
        ("m3", "Model Alpha improved accuracy, but Model Beta did not improve accuracy.", "Model Beta improved accuracy, but Model Alpha did not improve accuracy.", False),
        ("m4", "Accuracy reached 91.2% on the validation split but not the test split.", "Accuracy reached 91.2% on the test split but not the validation split.", False),
        ("m5", "The validation accuracy was 91.2% and the test accuracy was 82.3%.", "The validation accuracy was 82.3% and the test accuracy was 91.2%.", False),
        ("m6", "The optimization reduced latency, but did not reduce memory.", "The optimization reduced latency, but did not reduce memory.", True),
        ("m7", "The optimization reduced latency, but did not reduce memory.", "The optimization reduced memory, but did not reduce latency.", False),
        ("vi1", "Mô hình tăng accuracy, không tăng recall.", "Mô hình tăng recall, không tăng accuracy.", False),
        ("vi2", "Tối ưu làm giảm độ trễ, không giảm bộ nhớ.", "Tối ưu làm giảm bộ nhớ, không giảm độ trễ.", False),
    ]
    for tag, src_t, clm_t, expected_ok in cases:
        aud_c, saved_c = _run_audit_and_mem(f"{tag}.db", src_t, [{"id": "c1", "claim": clm_t}])
        assert (aud_c["c1"]["status"] == "verified") is expected_ok, (tag, aud_c)
        assert (len(saved_c) == 1) is expected_ok, (tag, saved_c)


def test_v4_pr05_pr09_whole_number_gold_empty_trap_and_token_budget_guard(tmp_path, monkeypatch):
    import json
    import httpx

    from eval import ablation_benchmark as ab
    from eval import benchmark_reranker_matrix as bm

    # 1. Whole-number gold matching (7.4% != 77.4%) & empty retrieval is NOT a split-trap detection
    ext = tmp_path / "ext_v4"
    ext.mkdir()
    _make_multipage_pdf(ext / "alpha.pdf", ["The validation accuracy of the alpha models was 77.4% on the solar dataset."])
    qs = [
        {"id": "right", "selected_docs": ["alpha.pdf"], "query": "What is the accuracy on the solar dataset?", "expected_fact": "77.4%"},
        {"id": "wrong", "selected_docs": ["alpha.pdf"], "query": "What is the accuracy on the solar dataset?", "expected_fact": "7.4%"},
        {"id": "empty_trap", "selected_docs": ["alpha.pdf"], "query": "What is the accuracy on page 99?", "answerable": True, "tests_memory_split_trap": True, "candidate_draft_split_trap": "The test accuracy is 77.4%."},
    ]
    qf = ext / "q.json"
    qf.write_text(json.dumps(qs), encoding="utf-8")
    rep = ab.run_ablation_benchmark(
        pdf_dir=str(ext),
        queries_file=str(qf),
        experiments=["bm25_only", "multi_agent_hub", "multi_agent_memory"],
        include_document_extraction=False,
    )
    for exp_k in ("bm25_only", "multi_agent_hub", "multi_agent_memory"):
        rows = rep["per_query_results"][exp_k]
        assert rows[0]["task_success"] is True and rows[1]["task_success"] is False, (exp_k, rows[:2])
    for exp_k in ("multi_agent_hub", "multi_agent_memory"):
        assert not rep["per_query_results"][exp_k][2]["retrieved_ids"]
        assert rep["per_query_results"][exp_k][2]["task_success"] is False

    # 2. Token-capped reranker configs MUST NOT be valid_for_ranking, and live embedding latency is measured separately
    def _cap512_handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"worker_capabilities": {"max_rerank_candidates": 30, "max_rerank_tokens": 512, "supports_max_tokens": True, "embedding_dimension": 1024}})
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"model": "Qwen/Qwen3-Embedding-8B", "revision": "a" * 40, "dimension": 1024, "embeddings": [[1.0] + [0.0] * 1023 for _ in body["texts"]]})
        if request.url.path == "/api/rerank":
            n = len(body["candidates"])
            return httpx.Response(200, json={"model": "Qwen/Qwen3-Reranker-4B", "revision": "b" * 40, "effective_max_tokens": 512, "scores": [1.0] * n, "ranked_indices": list(range(n))})
        return httpx.Response(404)

    real_client = httpx.Client
    with monkeypatch.context() as mp:
        mp.setattr(bm.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(_cap512_handler), **kw))
        out = bm.run_reranker_benchmark_matrix(mode="live", remote_url="https://worker.invalid")
    ranked = [r for r in out["reranker_matrix"] if r.get("valid_for_ranking")]
    assert any(r["rerank_tokens"] == 512 for r in ranked)
    assert all(r["rerank_tokens"] == r["actual_reranker_max_tokens"] for r in ranked)
    assert out["embedding_dimension_comparison"][0]["status"] == "measured_live_embedding_only"
    assert "p95_latency_ms" in out["embedding_dimension_comparison"][0]


def test_modal_embedding_2048_tokens_8192_chars_api_and_index_contract(tmp_path, monkeypatch):
    import modal_deploy.modal_server as ms
    from agents.agent1_retrieval.tools.vector_index import PersistentVectorIndex
    from agents.agent1_retrieval.tools.worker_capabilities import (
        clear_worker_capabilities_cache,
        register_worker_capabilities,
        resolve_embedding_max_chars,
    )

    clear_worker_capabilities_cache()
    monkeypatch.setenv("REMOTE_INFERENCE_TOKEN", "sync-2048-tok")
    monkeypatch.delenv("REMOTE_DENSE_MAX_CHARS", raising=False)
    monkeypatch.setenv("MODAL_SERVERLESS_MODE", "true")

    assert ms.EMBEDDING_MAX_TOKENS == 2048
    assert ms.EMBEDDING_MAX_CHARS == 8192

    class _MockEmbed2048:
        model = object()
        model_id = "Qwen/Qwen3-Embedding-8B"
        dim = 4096
        max_tokens = 2048
        revision = ms._compute_model_revision(model_id, extra="dim=4096|max_tok=2048")
        seen_lengths: list[int] = []

        def _embed_local(self, texts: list[str], input_type: str = "auto") -> dict[str, Any]:
            self.seen_lengths.extend(len(t) for t in texts)
            return {
                "model": self.model_id,
                "revision": self.revision,
                "dimension": self.dim,
                "embeddings": [[1.0] + [0.0] * (self.dim - 1) for _ in texts],
                "tokens": 64,
            }

    worker = _MockEmbed2048()
    emb_tc = TestClient(ms.build_embedding_fastapi_app(worker))
    gw_tc = TestClient(ms.build_specialist_fastapi_app(_MockGateway(embed_dim=4096)))
    hdr = {"Authorization": "Bearer sync-2048-tok"}

    # 1. Both EmbeddingWorker and SpecialistGateway /health declare 2048 tokens & 8192 chars
    for tc in (emb_tc, gw_tc):
        h = tc.get("/health")
        assert h.status_code == 200
        wc = h.json()["worker_capabilities"]
        assert wc["max_embedding_tokens"] == 2048
        assert wc["max_embedding_chars"] == 8192

    # 2. Validate the character boundary independently of tokenizer truncation.
    long_passage_6500 = ("Scientific table row metric 98.7% " * 190).strip()  # 6,459 chars (>4096, <=8192)
    assert 6000 < len(long_passage_6500) < 8192
    assert emb_tc.post("/api/embed", headers=hdr, json={"texts": [long_passage_6500], "input_type": "passage"}).status_code == 200
    assert gw_tc.post("/api/embed", headers=hdr, json={"texts": [long_passage_6500], "input_type": "passage"}).status_code == 200
    for tc in (emb_tc, gw_tc):
        for length, expected in ((8192, 200), (8193, 422)):
            payload = {"texts": ["x" * length], "input_type": "passage"}
            assert tc.post("/api/embed", headers=hdr, json=payload).status_code == expected
    assert worker.seen_lengths == [len(long_passage_6500), 8192]
    # Rerank schema stays protected at 4096 chars
    assert gw_tc.post("/api/rerank", headers=hdr, json={"query": "q", "candidates": ["x" * 4200, "ok"]}).status_code == 422

    # 3. Client capability negotiation: Modal URL unlocks 8192 even before /health; legacy Kaggle keeps 1400 safety
    modal_url = "https://nguyentatmanh--research-assist-embeddingworker-web.us-east.modal.run"
    kaggle_url = "https://legacy-kaggle-t4.invalid"
    assert resolve_embedding_max_chars(modal_url, "Qwen/Qwen3-Embedding-8B") == 8192
    assert resolve_embedding_max_chars(kaggle_url, "Qwen/Qwen3-Embedding-8B") == 1400
    register_worker_capabilities("https://custom-selfhosted.invalid", emb_tc.get("/health").json())
    assert resolve_embedding_max_chars("https://custom-selfhosted.invalid", "Qwen/Qwen3-Embedding-8B") == 8192

    # 4. Explicit pre-index followed by a lookup of the same single passage.
    sent_lengths: list[int] = []

    def modal_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("input_type") == "passage":
            sent_lengths.extend(len(t) for t in body["texts"])
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "revision": worker.revision,
                "dimension": 4096,
                "embeddings": [[1.0] + [0.0] * 4095 for _ in body["texts"]],
            },
        )

    vidx = PersistentVectorIndex(db_path=tmp_path / "sync_2048.db")
    doc_sha = "9" * 64
    chunks = [{"id": "c_long", "document_sha256": doc_sha, "text": long_passage_6500}]
    with httpx.Client(transport=httpx.MockTransport(modal_transport)) as hc:
        info = vidx.index_document_chunks(
            chunks, document_sha256=doc_sha, client=hc, url=modal_url, model="Qwen/Qwen3-Embedding-8B"
        )
        assert info["state"] == "READY" and info["embedded_now"] == 1
        assert sent_lengths == [len(long_passage_6500)]

        ranked, _, meta = vidx.rank_full_document_pool(
            "What is the table metric?",
            chunks,
            top_k=1,
            client=hc,
            url=modal_url,
            model="Qwen/Qwen3-Embedding-8B",
            timeout=30.0,
        )
        assert ranked[0]["id"] == "c_long"
        assert meta["embedded_now"] == 0 and meta["cache_hits"] == 1
    clear_worker_capabilities_cache()
