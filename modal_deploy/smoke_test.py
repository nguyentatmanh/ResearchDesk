"""End-to-end smoke test for the deployed Modal Triple-L4 Specialist Server (PR-01 → PR-09).

Verifies:
  1. GET  /health                   -> truthful components + worker_capabilities (zero fake GPU claims)
  2. GET  /openapi.json             -> HTTP 200 valid OpenAPI schema (catches FastAPI 422 regression)
  3. POST /api/embed                -> explicit input_type="query" & "passage", dimension header/body sync
  4. POST /api/rerank               -> Qwen3-Reranker-4B + LoRA ranking order
  5. POST /api/factcheck            -> XLM-R fine-tuned NLI Vietnamese SUPPORT check
  6. POST /api/summarize/critic     -> accepts legacy `answer` & returns canonical SummarizerCriticOutput
  7. POST /api/writer               -> respects `format="claim_order"` permutation schema
  8. POST /api/generate & /generate -> primary + backward-compatible reasoning route
  9. GET  /health?verify=true       -> Bearer auth (401 without token) + 60s rate limit (429 on repeat)
 10. Direct EmbeddingWorker URL     -> optional (--embedding-url) cold-start isolation check

Usage:
  python modal_deploy/smoke_test.py <MODAL_GATEWAY_URL> [REMOTE_INFERENCE_TOKEN]
  python modal_deploy/smoke_test.py <MODAL_GATEWAY_URL> <TOKEN> --embedding-url <MODAL_EMBED_URL>
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.schemas import SummarizerCriticOutput


RequestFn = Callable[[str, dict[str, Any] | None, str], tuple[int, Any, dict[str, str]]]


def _urllib_request(
    url: str,
    payload: dict[str, Any] | None = None,
    token: str = "",
) -> tuple[int, Any, dict[str, str]]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=420) as resp:
            raw = resp.read().decode("utf-8")
            try:
                body = json.loads(raw)
            except ValueError:
                body = raw
            return int(resp.status), body, {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except ValueError:
            body = raw
        return int(exc.code), body, {k.lower(): v for k, v in exc.headers.items()}


def run_smoke_checks(
    base_url: str,
    *,
    token: str = "",
    embedding_url: str = "",
    skip_generate: bool = False,
    verify_reasoning: bool = False,
    request_fn: RequestFn | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    req = request_fn or _urllib_request
    base = base_url.rstrip("/")
    results: dict[str, Any] = {"base_url": base, "checks": {}}

    def _log(msg: str) -> None:
        if verbose:
            print(msg)

    # 1. GET /health
    _log(f"1. Checking GET {base}/health ...")
    st, health, _ = req(f"{base}/health", None, token)
    assert st == 200, f"/health returned HTTP {st}: {health}"
    assert isinstance(health, dict) and "components" in health, f"Missing truthful components in /health: {health}"
    assert "worker_capabilities" in health, f"Missing worker_capabilities in /health: {health}"
    caps = health["worker_capabilities"]
    assert caps.get("supports_input_type") is True, f"Expected supports_input_type=True: {caps}"
    assert int(caps.get("max_embedding_tokens") or 0) >= 2048, f"Expected max_embedding_tokens>=2048: {caps}"
    assert int(caps.get("max_embedding_chars") or 0) >= 8192, f"Expected max_embedding_chars>=8192: {caps}"
    results["checks"]["health"] = {
        "status": st,
        "ready": health.get("ready"),
        "local_gpus_attached": health.get("local_gpus_attached"),
        "configured_gpu_containers": health.get("configured_gpu_containers"),
        "worker_capabilities": caps,
    }
    _log(f"   OK: ready={health.get('ready')} caps={caps}")

    # 2. GET /openapi.json (PR-01 FastAPI module-level schema check)
    _log(f"2. Checking GET {base}/openapi.json ...")
    st, oapi, _ = req(f"{base}/openapi.json", None, token)
    assert st == 200 and isinstance(oapi, dict) and "/api/embed" in (oapi.get("paths") or {}), (
        f"/openapi.json check failed (HTTP {st})"
    )
    results["checks"]["openapi"] = {"status": st, "paths": len(oapi.get("paths") or {})}
    _log(f"   OK: OpenAPI paths={len(oapi.get('paths') or {})}")

    # 3. POST /api/embed (explicit input_type query & passage + dimension check)
    _log(f"3. Checking POST {base}/api/embed (input_type=query & passage) ...")
    st_q, emb_q, hdr_q = req(
        f"{base}/api/embed",
        {"texts": ["Deep learning for imbalanced data classification"], "input_type": "query"},
        token,
    )
    assert st_q == 200, f"/api/embed query returned HTTP {st_q}: {emb_q}"
    dim_q = len(emb_q["embeddings"][0])
    assert emb_q.get("dimension") == dim_q, f"Declared dim {emb_q.get('dimension')} != vector len {dim_q}"
    assert dim_q in (1024, 2048, 4096), f"Unexpected embedding dim {dim_q}"
    hdr_dim = hdr_q.get("x-research-embedding-dim")
    if hdr_dim is not None:
        assert int(hdr_dim) == dim_q, f"Header X-Research-Embedding-Dim={hdr_dim} != {dim_q}"

    st_p, emb_p, _ = req(
        f"{base}/api/embed",
        {"texts": ["x" * 8192], "input_type": "passage"},
        token,
    )
    assert st_p == 200, f"/api/embed passage returned HTTP {st_p}: {emb_p}"
    assert len(emb_p["embeddings"][0]) == dim_q, "Query/passage embedding dimension mismatch!"
    assert emb_p.get("model") == emb_q.get("model"), "Query/passage model mismatch!"
    results["checks"]["embed"] = {"status": st_q, "model": emb_q.get("model"), "dimension": dim_q}
    _log(f"   OK: model={emb_q.get('model')} dim={dim_q} (query + passage synced)")

    # 4. POST /api/rerank
    _log(f"4. Checking POST {base}/api/rerank (Qwen3-Reranker-4B + LoRA) ...")
    st_rk, rk, _ = req(
        f"{base}/api/rerank",
        {
            "query": "What accuracy did Transfer Learning ResNet-18 achieve?",
            "candidates": [
                "Transfer Learning with ResNet-18 achieved 95.20% accuracy and 95.19% F1-score.",
                "The dataset contains images of cats and dogs collected from public repositories.",
            ],
        },
        token,
    )
    assert st_rk == 200, f"/api/rerank returned HTTP {st_rk}: {rk}"
    assert rk["ranked_indices"][0] == 0, f"Reranker failed to rank relevant passage #0 first: {rk}"
    results["checks"]["rerank"] = {"status": st_rk, "model": rk.get("model"), "scores": rk.get("scores")}
    _log(f"   OK: model={rk.get('model')} scores={[round(float(s), 4) for s in rk['scores']]}")

    # 5. POST /api/factcheck
    _log(f"5. Checking POST {base}/api/factcheck (XLM-R NLI) ...")
    st_fc, fc, hdr_fc = req(
        f"{base}/api/factcheck",
        {
            "context": "Phương pháp Transfer Learning với mô hình ResNet-18 đạt độ chính xác 95.20% và F1-score 95.19%.",
            "claims": ["Transfer Learning với ResNet-18 đạt độ chính xác 95,20%."],
        },
        token,
    )
    assert st_fc == 200, f"/api/factcheck returned HTTP {st_fc}: {fc}"
    ev = fc["evaluations"][0]
    assert ev["verdict"] == "SUPPORT", f"Expected SUPPORT verdict, got: {ev}"
    results["checks"]["factcheck"] = {
        "status": st_fc,
        "model": hdr_fc.get("x-research-model"),
        "verdict": ev["verdict"],
        "confidence": ev["confidence"],
    }
    _log(f"   OK: verdict={ev['verdict']} conf={float(ev['confidence']):.3f}")

    # 6. POST /api/summarize/critic (PR-02 legacy `answer` + canonical schema check)
    if not skip_generate:
        _log(f"6. Checking POST {base}/api/summarize/critic (legacy `answer` + canonical `is_supported`) ...")
        st_cr, cr, _ = req(
            f"{base}/api/summarize/critic",
            {
                "query": "What accuracy did ResNet-18 achieve?",
                "answer": "ResNet-18 achieved 95.20% accuracy [p. 1].",
                "context": "Transfer Learning with ResNet-18 achieved 95.20% accuracy and 95.19% F1-score.",
            },
            token,
        )
        assert st_cr == 200, f"/api/summarize/critic returned HTTP {st_cr}: {cr}"
        parsed_critic = SummarizerCriticOutput.from_dict(cr)
        assert "is_supported" in cr, f"Critic response missing required `is_supported`: {cr}"
        assert parsed_critic.is_supported is True and parsed_critic.action == "approve", (
            f"Expected supported approve from Critic on grounded draft, got action={parsed_critic.action} "
            f"is_supported={parsed_critic.is_supported} raw={cr}"
        )
        results["checks"]["critic"] = {
            "status": st_cr,
            "raw_action": cr.get("action"),
            "parsed_action": parsed_critic.action,
            "is_supported": parsed_critic.is_supported,
        }
        _log(
            f"   OK: raw_action={cr.get('action')} parsed_action={parsed_critic.action} "
            f"is_supported={parsed_critic.is_supported}"
        )

        # 7. POST /api/writer with format="claim_order"
        _log(f"7. Checking POST {base}/api/writer (format=claim_order) ...")
        writer_claims = [
            {"id": "c1", "text": "ResNet-18 achieved 95.20% accuracy."},
            {"id": "c2", "text": "Dataset contains 10,000 samples."},
        ]
        st_wr, wr, _ = req(
            f"{base}/api/writer",
            {
                "query": "Summarize key findings",
                "format": "claim_order",
                "claims": writer_claims,
            },
            token,
        )
        assert st_wr == 200, f"/api/writer returned HTTP {st_wr}: {wr}"
        order = wr.get("claim_order")
        assert (
            isinstance(order, list)
            and all(isinstance(i, int) and not isinstance(i, bool) for i in order)
            and sorted(order) == list(range(len(writer_claims)))
        ), f"Writer claim_order must be a valid permutation of 0..{len(writer_claims)-1}, got: {wr}"
        results["checks"]["writer_claim_order"] = {"status": st_wr, "claim_order": order}
        _log(f"   OK: claim_order={order}")

        # 8. POST /api/generate & legacy /generate
        _log(f"8. Checking POST {base}/api/generate and legacy POST {base}/generate ...")
        gen_payload = {
            "prompt": 'Return ONLY valid JSON: {"status": "ok"}',
            "max_tokens": 32,
            "temperature": 0.0,
        }
        st_g1, g1, _ = req(f"{base}/api/generate", gen_payload, token)
        st_g2, g2, _ = req(f"{base}/generate", gen_payload, token)
        assert st_g1 == 200 and str(g1.get("text") or "").strip(), f"/api/generate failed: {st_g1} {g1}"
        assert st_g2 == 200 and str(g2.get("text") or "").strip(), f"/generate failed: {st_g2} {g2}"
        results["checks"]["generate"] = {"api_status": st_g1, "legacy_status": st_g2}
        _log(f"   OK: /api/generate & /generate both returned 200")
    else:
        results["checks"]["critic"] = {"skipped": True}
        results["checks"]["writer_claim_order"] = {"skipped": True}
        results["checks"]["generate"] = {"skipped": True}

    # 9. GET /health?verify=true auth + rate-limit gate
    verify_qs = "verify=true&verify_reasoning=true" if verify_reasoning else "verify=true"
    _log(f"9. Checking GET {base}/health?{verify_qs} (auth + 429 rate-limit protection) ...")
    st_unauth, _, _ = req(f"{base}/health?{verify_qs}", None, "")
    assert st_unauth in (401, 403, 503), f"Unauthenticated /health?verify=true must be rejected, got HTTP {st_unauth}"
    st_v1, v1, _ = req(f"{base}/health?{verify_qs}", None, token)
    st_v2, _, _ = req(f"{base}/health?{verify_qs}", None, token)
    assert st_v1 == 200, f"Authenticated /health?verify=true failed (HTTP {st_v1}): {v1}"
    assert st_v2 == 429, f"Expected HTTP 429 rate-limit on rapid repeat /health?verify=true, got {st_v2}"
    results["checks"]["health_verify"] = {
        "unauth_status": st_unauth,
        "first_auth_status": st_v1,
        "repeat_status": st_v2,
    }
    _log(f"   OK: unauth={st_unauth} first_auth={st_v1} rapid_repeat={st_v2}")

    # 10. Optional Direct EmbeddingWorker URL check (PR-08 cold-start isolation)
    if embedding_url:
        eb = embedding_url.rstrip("/")
        _log(f"10. Checking direct EmbeddingWorker ASGI {eb} ...")
        st_eh, eh, _ = req(f"{eb}/health", None, token)
        st_ee, ee, _ = req(
            f"{eb}/api/embed",
            {"texts": ["x" * 8192], "input_type": "passage"},
            token,
        )
        assert (
            st_eh == 200
            and eh.get("role") == "embedding_worker"
            and int(eh.get("worker_capabilities", {}).get("max_embedding_tokens", 0)) >= 2048
            and int(eh.get("worker_capabilities", {}).get("max_embedding_chars", 0)) >= 8192
            and (eh.get("capabilities") or {}).get("embedding") is True
            and (eh.get("capabilities") or {}).get("reranker") is False
        ), f"Direct embed /health failed: {st_eh} {eh}"
        assert st_ee == 200 and ee.get("dimension") == len(ee["embeddings"][0]), f"Direct embed failed: {st_ee} {ee}"
        results["checks"]["direct_embedding_worker"] = {
            "health_status": st_eh,
            "embed_status": st_ee,
            "dimension": ee.get("dimension"),
        }
        _log(f"   OK: direct EmbeddingWorker ready (dim={ee.get('dimension')})")

    _log("\nALL MODAL TRIPLE-L4 SMOKE CHECKS PASSED!")
    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Modal Triple-L4 Specialist Server Smoke Test")
    parser.add_argument("base_url", help="SpecialistGateway base URL (REMOTE_INFERENCE_URL)")
    parser.add_argument("token", nargs="?", default="", help="Bearer REMOTE_INFERENCE_TOKEN")
    parser.add_argument("--embedding-url", default="", help="Optional direct EmbeddingWorker URL (REMOTE_EMBEDDING_URL)")
    parser.add_argument("--skip-generate", action="store_true", help="Skip ReasoningWorker 32B endpoints")
    parser.add_argument("--verify-reasoning", action="store_true", help="Include ReasoningWorker in /health?verify=true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_smoke_checks(
        args.base_url,
        token=args.token,
        embedding_url=args.embedding_url,
        skip_generate=args.skip_generate,
        verify_reasoning=args.verify_reasoning,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
