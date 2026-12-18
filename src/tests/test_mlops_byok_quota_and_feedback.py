"""
Comprehensive offline unit & integration tests for Wave 62:
  - Per-run BYOK isolation (including Vision/FigureReader and RunConfig manifest non-leakage)
  - Per-key 429 cooldown isolation & multi-key pool rotation without invalidating SQLite cache
  - Proxy-aware daily quota enforcement (query / upload / scout) & Qwen3-14B fallback routing
  - Public Demo Mode with strict Admin / SSRF route lockout & backward-compatible auth
  - Zero-Idle-Burn Modal standby check & Modal cold-start timeout elevation
  - Feedback Data Flywheel (/api/feedback, /api/mlops/status, export_feedback_dataset)
  - Model Registry schema validation & MLOps experiment tracker / promotion gate
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from api import app as api_module
from api import auth, quota
from api.run_manifest import manifest_event
from core import figure_reader
from core.config import RunConfig, settings, use_run_config
from core.provider_router import is_gemini_permitted, provider_router
from eval.export_feedback_dataset import export_feedback_dataset
from eval.mlops_tracker import check_promotion_gate, load_experiment_runs, log_experiment_run
from utils import llm_client as llm_module
from utils import local_vulkan_setup as lvs_module

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_byok_isolation_and_manifest_never_leaks_keys(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyServerKey000000000000000000")
    monkeypatch.setattr(settings, "GEMINI_API_KEYS", "AIzaSyServerKey000000000000000000,AIzaSyServerKey22222222222222222")

    cfg_a = RunConfig.capture(gemini_api_key="AIzaSyUserAByokKey111111111111111", byok_active=True)
    cfg_b = RunConfig.capture(gemini_api_key="AIzaSyUserBByokKey222222222222222", byok_active=True)

    assert cfg_a.GEMINI_API_KEY == "AIzaSyUserAByokKey111111111111111"
    assert cfg_b.GEMINI_API_KEY == "AIzaSyUserBByokKey222222222222222"
    assert cfg_a.GEMINI_API_KEYS == ""
    assert cfg_b.GEMINI_API_KEYS == ""
    assert "AIzaSyUserA" not in repr(cfg_a)
    assert "AIzaSyUserB" not in repr(cfg_b)

    ev = manifest_event(cfg_a, mode="hybrid", auto_scout=False, scout_enabled=False, reflection_loops=1)
    serialized = json.dumps(ev, ensure_ascii=False)
    assert "AIzaSyUserA" not in serialized
    assert "AIzaSyServerKey" not in serialized

    client = llm_module.UnifiedLLMClient()
    with use_run_config(cfg_a):
        assert client._resolve_gemini_keys(client.settings) == ["AIzaSyUserAByokKey111111111111111"]
    with use_run_config(cfg_b):
        assert client._resolve_gemini_keys(client.settings) == ["AIzaSyUserBByokKey222222222222222"]


def test_figure_reader_respects_byok_and_force_qwen_fallback(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyServerVisionKey0000000000000")
    monkeypatch.setenv("FIGURE_VISION_PROVIDER", "gemini")

    byok_cfg = RunConfig.capture(gemini_api_key="AIzaSyUserVisionByokKey9999999999", byok_active=True)
    with use_run_config(byok_cfg):
        assert figure_reader._active_gemini_vision_key(byok_cfg) == "AIzaSyUserVisionByokKey9999999999"
        assert figure_reader._resolve_vision_provider("gemini", "hybrid") == "gemini"

    qwen_cfg = RunConfig.capture(force_qwen_fallback=True)
    with use_run_config(qwen_cfg):
        assert figure_reader._active_gemini_vision_key(qwen_cfg) == ""
        assert figure_reader._resolve_vision_provider("gemini", "hybrid") == ""
        assert figure_reader._resolve_vision_provider("auto", "hybrid") == ""


def test_multi_key_rotation_cache_stability_and_byok_cooldown_isolation(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyPoolKeyOne00000000000000000")
    monkeypatch.setattr(
        settings,
        "GEMINI_API_KEYS",
        "AIzaSyPoolKeyOne00000000000000000,AIzaSyPoolKeyTwo00000000000000000",
    )
    monkeypatch.setattr(settings, "DEFAULT_LLM_MODEL", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "FALLBACK_LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(llm_module, "log_api_usage", lambda *a, **kw: None)

    client = llm_module.UnifiedLLMClient()

    # 1. Cache key stays identical across server key rotation (no raw secret hashed)
    cfg_k1 = RunConfig.capture(gemini_api_key="AIzaSyPoolKeyOne00000000000000000", byok_active=False)
    cfg_k2 = RunConfig.capture(gemini_api_key="AIzaSyPoolKeyTwo00000000000000000", byok_active=False)
    with use_run_config(cfg_k1):
        h1 = client._build_cache_key(
            target_mode="gemini", agent="summarizer", prompt="Q", system_instruction="S",
            json_mode=True, temperature=0.0, max_tokens=512,
        )
    with use_run_config(cfg_k2):
        h2 = client._build_cache_key(
            target_mode="gemini", agent="summarizer", prompt="Q", system_instruction="S",
            json_mode=True, temperature=0.0, max_tokens=512,
        )
    assert h1 == h2

    # 2. Key #1 hits 429 -> rotates to Key #2 on the SAME model without cascading to fallback model
    seen_calls: list[tuple[str, str]] = []

    def transport_rotate(request: httpx.Request) -> httpx.Response:
        key = request.headers.get("x-goog-api-key", "")
        seen_calls.append((key, request.url.path))
        if key == "AIzaSyPoolKeyOne00000000000000000":
            return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "ok-from-key-2"}]}}]},
        )

    pool_cfg = RunConfig.capture()
    with httpx.Client(transport=httpx.MockTransport(transport_rotate)) as http:
        client.http_client = http
        with use_run_config(pool_cfg):
            out = client._call_gemini("Hello")
    assert out == "ok-from-key-2"
    assert len(seen_calls) == 2
    assert seen_calls[0][0] == "AIzaSyPoolKeyOne00000000000000000"
    assert seen_calls[1][0] == "AIzaSyPoolKeyTwo00000000000000000"
    assert seen_calls[0][1] == seen_calls[1][1]

    # 3. Server key in cooldown MUST NOT block a BYOK user on the same singleton client
    client._quota_cooldown_until.clear()
    client._quota_429_strikes.clear()
    monkeypatch.setattr(settings, "GEMINI_API_KEYS", "")
    server_cfg = RunConfig.capture(gemini_api_key="AIzaSyServerExhausted000000000000", byok_active=False)
    byok_cfg = RunConfig.capture(gemini_api_key="AIzaSyUserFreshByokKey00000000000", byok_active=True)

    def transport_byok_isolation(request: httpx.Request) -> httpx.Response:
        key = request.headers.get("x-goog-api-key", "")
        if key == "AIzaSyServerExhausted000000000000":
            return httpx.Response(429, json={"error": {"message": "exceeded your current quota daily"}})
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "byok-success"}]}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(transport_byok_isolation)) as http:
        client.http_client = http
        with use_run_config(server_cfg):
            with pytest.raises(RuntimeError):
                client._call_gemini("Server call hits 429")
        # Immediately call with BYOK key on same model -> must succeed!
        with use_run_config(byok_cfg):
            assert client._call_gemini("BYOK call succeeds") == "byok-success"


def test_force_qwen_fallback_router_and_byok_capability_probe(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyServerKey000000000000000000")
    monkeypatch.setattr(settings, "HYBRID_PROVIDER_PROFILE", "gemini_first")
    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "https://demo--research-assist-specialistgateway-web.modal.run")

    # 1. Under FORCE_QWEN_FALLBACK=True, Gemini is blocked across all roles and router uses gpu_finetune
    qwen_cfg = RunConfig.capture(force_qwen_fallback=True)
    caps = {
        "gemini": {"online": True},
        "gpu_finetune": {"online": True, "capabilities": {"qwen_cluster": True, "factcheck": True}},
        "kaggle_max": {"online": False, "has_vllm_32b": False},
    }
    with use_run_config(qwen_cfg):
        assert is_gemini_permitted("hybrid", role="generator") is False
        assert is_gemini_permitted("gemini", role="writer") is False
        gen_chain = provider_router.resolve_chain("generator", state={"complexity": "HIGH"}, caps=caps)
        plan_chain = provider_router.resolve_chain("planner", state={}, caps=caps)
        assert "gemini" not in gen_chain
        assert gen_chain[0] == "gpu_finetune"
        assert "gemini" not in plan_chain
        assert plan_chain[0] == "gpu_finetune"

    # 2. Server daily cap (>= 1480) must NOT disable Gemini for a BYOK user in probe_all_capabilities
    monkeypatch.setattr(lvs_module, "probe_ollama_models", lambda *a, **kw: {"online": False, "cpu_max_model": "local", "models": []})
    monkeypatch.setattr(lvs_module, "probe_kaggle_worker", lambda *a, **kw: {"online": False, "url": "", "adapters": []})
    monkeypatch.setattr("core.db.get_daily_api_usage", lambda provider="gemini": {"used": 1500, "limit": 1500})

    server_cfg = RunConfig.capture(gemini_api_key="AIzaSyServerKey000000000000000000", byok_active=False)
    byok_cfg = RunConfig.capture(gemini_api_key="AIzaSyUserByokKey0000000000000000", byok_active=True)

    with use_run_config(server_cfg):
        server_caps = lvs_module.probe_all_capabilities(force_refresh=True, live_gemini_probe=False)
    with use_run_config(byok_cfg):
        byok_caps = lvs_module.probe_all_capabilities(force_refresh=True, live_gemini_probe=False)

    assert server_caps["gemini"]["online"] is False
    assert byok_caps["gemini"]["online"] is True
    assert byok_caps["gemini"]["model_access_status"] == "byok_ready"


def test_modal_cold_start_timeout_and_zero_idle_burn(monkeypatch):
    client = llm_module.UnifiedLLMClient()

    # Non-Modal Kaggle URL keeps tight defaults
    kaggle_cfg = RunConfig.capture(remote_inference_url="https://abc.trycloudflare.com")
    with use_run_config(kaggle_cfg):
        assert client._endpoint_timeout("api/factcheck", None) == 30.0
        assert client._endpoint_timeout("api/embed", None) == 45.0

    # Modal URL elevates cold-start timeouts
    modal_cfg = RunConfig.capture(remote_inference_url="https://user--research-assist-specialistgateway-web.modal.run")
    with use_run_config(modal_cfg):
        assert client._endpoint_timeout("api/factcheck", None) >= 120.0
        assert client._endpoint_timeout("api/embed", None) >= 120.0
        assert client._endpoint_timeout("generate", None) >= 150.0


def test_public_demo_admin_lockout_zero_idle_burn_and_quota(monkeypatch, research_db):
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", False)
    monkeypatch.setattr(auth, "AUTH_SECRET_PASSWORD", "")
    monkeypatch.setattr(auth, "AUTH_PUBLIC_DEMO_MODE", True)
    monkeypatch.setattr(auth, "AUTH_ADMIN_TOKEN", "super-admin-token-xyz")
    monkeypatch.setattr(auth, "_sessions", {})
    monkeypatch.setattr(settings, "APP_PUBLIC_DEMO_MODE", True)
    monkeypatch.setattr(settings, "APP_ADMIN_TOKEN", "super-admin-token-xyz")
    monkeypatch.setattr(settings, "FREE_DAILY_QUERY_LIMIT", 2)
    monkeypatch.setattr(settings, "FREE_DAILY_UPLOAD_LIMIT", 1)
    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "https://user--research-assist-specialistgateway-web.modal.run")
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")

    client = TestClient(api_module.app, base_url="https://demo.modal.run")

    # 1. Guest gets passwordless access to public routes, admin_access=False
    st = client.get("/api/auth/status").json()
    assert st["authenticated"] is True
    assert st["public_demo_mode"] is True
    assert st["admin_access"] is False

    # 2. Zero-Idle-Burn: /api/config/remote-url/test returns standby without making outbound HTTP
    monkeypatch.setattr(
        httpx.AsyncClient,
        "get",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Must not wake Modal GPU on standby check!")),
    )
    probe = client.get("/api/config/remote-url/test").json()
    assert probe["is_online"] is True
    assert probe["standby"] is True
    assert probe["serverless"] is True

    # 3. Admin / SSRF / destructive routes return 403 for guests
    for method, path, body in (
        ("POST", "/api/config/remote-url", {"remote_url": "http://169.254.169.254"}),
        ("POST", "/api/config/mode", {"mode": "cpu_min"}),
        ("POST", "/api/config/agents", {"agent_modes": {"writer": "cpu_min"}}),
        ("POST", "/api/cache/clear", None),
        ("DELETE", "/api/documents/doc_123", None),
        ("DELETE", "/api/runs", None),
        ("GET", "/api/logs/recent", None),
        ("GET", "/api/diagnostics", None),
    ):
        resp = client.request(method, path, json=body)
        assert resp.status_code == 403, f"Expected 403 on {method} {path}, got {resp.status_code}"

    # 4. Admin with Bearer APP_ADMIN_TOKEN can access admin routes cleanly
    admin_hdr = {"Authorization": "Bearer super-admin-token-xyz"}
    assert client.get("/api/logs/recent", headers=admin_hdr).status_code == 200
    assert client.get("/api/auth/status", headers=admin_hdr).json()["admin_access"] is True

    # 5. Proxy-aware quota (X-Forwarded-For): 2 free queries, 3rd pivots to qwen_fallback, BYOK bypasses
    #    Also verifies spoofed left-side XFF cannot evade the right-most proxy-appended public IP!
    class _FakeRun:
        def __init__(self, run_id: str):
            self.record = {"id": run_id, "status": "completed", "question": "Q", "reasoning_trace": []}

    captured_configs: list[RunConfig] = []

    async def fake_start(req_obj, **kw):
        captured_configs.append(req_obj.config)
        return _FakeRun(f"run_{len(captured_configs)}")

    monkeypatch.setattr(api_module.research_runs, "start", fake_start)

    hdr_user = {"X-Forwarded-For": "1.2.3.4, 203.0.113.10"}
    r1 = client.post("/api/runs", json={"query": "Q1", "mode": "hybrid"}, headers=hdr_user)
    assert r1.status_code == 200 and r1.json()["quota_mode"] == "server_pool"
    assert r1.json()["quota_remaining"] == 1

    # Attacker tries spoofing left-side IP while proxy still appends 203.0.113.10 -> same bucket!
    hdr_spoof = {"X-Forwarded-For": "9.9.9.9, 203.0.113.10"}
    r2 = client.post("/api/runs", json={"query": "Q2", "mode": "hybrid"}, headers=hdr_spoof)
    assert r2.status_code == 200 and r2.json()["quota_mode"] == "server_pool"
    assert r2.json()["quota_remaining"] == 0

    # 3rd query without BYOK -> auto-pivots to Modal Qwen3-14B fallback
    r3 = client.post("/api/runs", json={"query": "Q3", "mode": "gemini"}, headers=hdr_user)
    assert r3.status_code == 200 and r3.json()["quota_mode"] == "qwen_fallback"
    assert captured_configs[-1].FORCE_QWEN_FALLBACK is True

    # 4th query WITH BYOK key -> bypasses daily limit and runs strictly on BYOK key
    hdr_byok = {**hdr_user, "X-Gemini-Api-Key": "AIzaSyPersonalKey1234567890abcdef"}
    r4 = client.post("/api/runs", json={"query": "Q4", "mode": "hybrid"}, headers=hdr_byok)
    assert r4.status_code == 200 and r4.json()["quota_mode"] == "byok"
    assert captured_configs[-1].BYOK_ACTIVE is True
    assert captured_configs[-1].GEMINI_API_KEY == "AIzaSyPersonalKey1234567890abcdef"
    assert captured_configs[-1].FORCE_QWEN_FALLBACK is False

    # Without REMOTE_INFERENCE_URL configured, exhausted non-BYOK client gets HTTP 429
    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "")
    r5 = client.post("/api/runs", json={"query": "Q5", "mode": "hybrid"}, headers=hdr_user)
    assert r5.status_code == 429

    # 6. Turning APP_PUBLIC_DEMO_MODE back off restores strict 401 behavior
    monkeypatch.setattr(auth, "AUTH_PUBLIC_DEMO_MODE", False)
    assert client.get("/api/runs").status_code == 401


def test_feedback_flywheel_mlops_status_and_export(monkeypatch, research_db, tmp_path: Path):
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", False)
    monkeypatch.setattr(auth, "AUTH_SECRET_PASSWORD", "")
    monkeypatch.setattr(auth, "AUTH_PUBLIC_DEMO_MODE", True)
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    # Seed two runs in isolated test DB
    research_db.save_run(
        run_id="run_good",
        question="What is the accuracy of ResNet-18?",
        status="completed",
        final_report="ResNet-18 achieved 95.20% accuracy.",
        verified_claims=[{"claim": "ResNet-18 achieved 95.20%.", "nli_confidence": 0.96}],
        rejected_claims=[],
    )
    research_db.save_run(
        run_id="run_bad",
        question="What is the F1 score?",
        status="completed",
        final_report="Hallucinated claim.",
        verified_claims=[],
        rejected_claims=[{"claim": "F1 is 99.9%", "verdict": "CONTRADICT", "reason": "Source says 95.19%"}],
    )

    client = TestClient(api_module.app, base_url="https://demo.modal.run")
    fb1 = client.post("/api/feedback", json={"run_id": "run_good", "rating": "like"})
    assert fb1.status_code == 200
    fb2 = client.post("/api/feedback", json={"run_id": "run_bad", "rating": "dislike", "comment": "Wrong F1 number"})
    assert fb2.status_code == 200

    # Check feedback_queue.jsonl created cleanly
    qpath = tmp_path / "feedback_queue.jsonl"
    assert qpath.is_file()
    lines = [json.loads(line) for line in qpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[1]["run_id"] == "run_bad" and lines[1]["rating"] == "dislike"

    # Check /api/mlops/status aggregates DB metrics + model registry
    status = client.get("/api/mlops/status").json()
    assert status["status"] == "ok"
    assert status["registry_version"] != "unknown"
    assert set(status["models"].keys()) >= {"embedding", "reranker", "factcheck", "qwen_judge"}
    assert status["metrics"]["feedback"]["like"] == 1
    assert status["metrics"]["feedback"]["dislike"] == 1
    assert status["metrics"]["total_runs"] == 2
    assert status["metrics"]["avg_nli_confidence"] == pytest.approx(0.96)

    # Check export_feedback_dataset exports dislike/rejected cases cleanly (excluding likes by default)
    out_jsonl = tmp_path / "exported.jsonl"
    summary = export_feedback_dataset(output_path=out_jsonl, queue_path=qpath, include_likes=False)
    assert summary["exported_count"] == 1
    assert summary["dislikes"] == 1
    exported = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert exported[0]["run_id"] == "run_bad"
    assert exported[0]["comment"] == "Wrong F1 number"


def test_model_registry_schema_and_mlops_promotion_gate(tmp_path: Path):
    reg_path = REPO_ROOT / "modal_deploy" / "model_registry.json"
    assert reg_path.is_file()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["registry_version"]
    assert reg["fingerprint_scheme"] == "filename_size_sha256_40"
    for role in ("embedding", "reranker", "factcheck", "qwen_judge"):
        spec = reg["models"][role]
        assert spec["version"]
        assert spec["base_model"]
        assert spec["stage"] in {"production", "candidate"}
        assert spec["rollback_target"]

    # Experiment tracker write & load round-trip
    runs_file = tmp_path / "mlops_runs.jsonl"
    rec = log_experiment_run(
        "xlmr-v1.2-eval",
        {"primary_score": 0.906, "m0_good_passed": 60, "m0_bad_traps_caught": 60, "contradict_to_support": 0},
        params={"lr": 2e-5},
        tags={"stage": "candidate"},
        runs_path=runs_file,
    )
    assert rec["run_id"].startswith("exp_")
    loaded = load_experiment_runs(runs_file)
    assert len(loaded) == 1 and loaded[0]["metrics"]["primary_score"] == pytest.approx(0.906)

    # Promotion gate: approve clean improvement, reject M0 drop or C->S regression
    baseline = {
        "primary_score": 0.906,
        "m0_good_passed": 60,
        "m0_bad_traps_caught": 60,
        "contradict_to_support": 0,
        "false_support_rate": 0.02,
    }
    good_cand = {**baseline, "primary_score": 0.915, "false_support_rate": 0.015}
    assert check_promotion_gate(good_cand, baseline)["approved"] is True

    bad_m0 = {**good_cand, "m0_bad_traps_caught": 59}
    res_m0 = check_promotion_gate(bad_m0, baseline)
    assert res_m0["approved"] is False and any("M0 gate" in r for r in res_m0["reasons"])

    bad_c2s = {**good_cand, "contradict_to_support": 1}
    res_c2s = check_promotion_gate(bad_c2s, baseline)
    assert res_c2s["approved"] is False and any("CONTRADICT -> SUPPORT" in r for r in res_c2s["reasons"])

    bad_drop = {**good_cand, "primary_score": 0.880}
    res_drop = check_promotion_gate(bad_drop, baseline)
    assert res_drop["approved"] is False and any("primary_score" in r for r in res_drop["reasons"])


def test_wave72_modal_hybrid_accuracy_32b_quota_and_latency_optimizations(monkeypatch, tmp_path: Path):
    """Verify gemini_first + 32B cross-family cold-start timeout + planner quota savings + Modal layout stub skip + Vision table recovery."""
    # 1. Modal Web & setup_secrets.ps1 ship optimal defaults
    modal_web_src = (REPO_ROOT / "modal_deploy" / "modal_web.py").read_text(encoding="utf-8")
    assert '"HYBRID_PROVIDER_PROFILE": "gemini_first"' in modal_web_src
    assert '"PLANNER_LLM_HIGH_COMPLEXITY_ONLY": "true"' in modal_web_src
    assert '"MODAL_REMOTE_LAYOUT_ENABLED": "false"' in modal_web_src
    assert '"DEFAULT_LLM_MODEL": "gemini-2.5-flash"' in modal_web_src

    secrets_src = (REPO_ROOT / "modal_deploy" / "setup_secrets.ps1").read_text(encoding="utf-8")
    assert "HYBRID_PROVIDER_PROFILE=gemini_first" in secrets_src
    assert "PLANNER_LLM_HIGH_COMPLEXITY_ONLY=true" in secrets_src
    assert "MODAL_SCALEDOWN_SECONDS=180" in secrets_src

    # 2. _batch_qwen_cross_lingual_nli honors Modal cold-start timeout (>45s) so Qwen3-32B never times out silently
    from core import verifier

    recorded_timeouts: list[float] = []

    class _FakeClient:
        def __init__(self, url: str):
            self.settings = type("Cfg", (), {
                "REMOTE_INFERENCE_URL": url,
                "REMOTE_TIMEOUT_SECONDS": 30,
                "MODAL_COLD_START_TIMEOUT_S": 120,
            })()

        def _post_worker(self, base_url, endpoint, payload, timeout, adapter):
            recorded_timeouts.append(float(timeout))
            return httpx.Response(200, json={
                "text": json.dumps({
                    "evaluations": [
                        {"claim_id": "c1", "verdict": "SUPPORT", "confidence": 0.96, "reason": "Verified by Qwen3-32B"}
                    ]
                })
            })

    cand = [{"claim_id": "c1", "claim": "Transformer đạt 28.4 BLEU.", "evidence": "Transformer Big achieves 28.4 BLEU."}]
    out_modal = verifier._batch_qwen_cross_lingual_nli(cand, _FakeClient("https://user--research-assist.us-east.modal.run"))
    assert out_modal["c1"]["status"] == "SUPPORT"
    assert recorded_timeouts[-1] == pytest.approx(120.0)

    out_local = verifier._batch_qwen_cross_lingual_nli(cand, _FakeClient("https://kaggle.example.com"))
    assert out_local["c1"]["status"] == "SUPPORT"
    assert recorded_timeouts[-1] == pytest.approx(30.0)

    # 3. GPUFinetuneReaderAgent skips useless PNG upload to Modal /api/reader/layout stub when MODAL_REMOTE_LAYOUT_ENABLED=False
    import fitz
    from modes.gpu_finetune.reader import GPUFinetuneReaderAgent
    from utils.llm_client import llm_client as global_llm_client

    pdf_file = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Transformer achieves 28.4 BLEU on WMT 2014 EN-DE.")
    doc.save(str(pdf_file))
    doc.close()

    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "https://user--research-assist.us-east.modal.run")
    monkeypatch.setattr(settings, "MODAL_REMOTE_LAYOUT_ENABLED", False)
    layout_calls: list[str] = []
    monkeypatch.setattr(
        global_llm_client.http_client,
        "post",
        lambda url, *a, **kw: (layout_calls.append(str(url)), (_ for _ in ()).throw(AssertionError("Must skip Modal layout stub!")))[1],
    )
    reader = GPUFinetuneReaderAgent()
    res = reader.run({
        "query": "What BLEU score did Transformer achieve?",
        "pdf_path": str(pdf_file),
        "pdf_paths": [str(pdf_file)],
        "retrieved_docs": [{"text": "Transformer achieves 28.4 BLEU on WMT 2014 EN-DE.", "page_no": 1, "doc_id": "doc_1", "source_path": str(pdf_file)}],
    })
    assert layout_calls == []
    assert len(res["source_units"]) >= 1

    # 4. Vision candidate list includes gemini-2.5-flash and skips cached 404 models
    from core import figure_reader

    figure_reader._VISION_404_UNTIL.clear()
    cands = figure_reader._gemini_vision_candidates(settings)
    assert "gemini-2.5-flash" in cands
    figure_reader._mark_vision_model_404("gemini-3.5-flash")
    cands_after = figure_reader._gemini_vision_candidates(settings)
    assert "gemini-3.5-flash" not in cands_after
    figure_reader._VISION_404_UNTIL.clear()

    # 5. HybridReaderAgent selectively calls read_table_vision ONLY when unresolved_table_references is non-empty
    from modes.hybrid.reader import HybridReaderAgent

    hr = HybridReaderAgent()
    vision_calls = {"n": 0}

    def fake_table_vision(png, q, mode="hybrid"):
        vision_calls["n"] += 1
        return [{"caption": "Table 1: WMT14 BLEU", "markdown": "| Model | BLEU |\n|---|---|\n| Transformer Big | 28.4 |"}]

    monkeypatch.setattr("core.figure_reader.read_table_vision", fake_table_vision)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyTestKey1234567890abcdef")
    monkeypatch.setattr(settings, "EXECUTION_MODE", "hybrid")

    # 5a. Clean result (no unresolved tables) -> 0 Vision calls
    clean_res = {"source_units": [{"text": "Normal text", "page_no": 1, "doc_id": "d1", "source_path": str(pdf_file)}], "document_schema": {"unresolved_table_references": []}}
    hr._recover_unresolved_tables_with_vision({"query": "Table 1 BLEU", "pdf_path": str(pdf_file)}, clean_res, {"gemini": {"online": True}})
    assert vision_calls["n"] == 0

    # 5b. Unresolved table -> calls read_table_vision once and appends table SourceUnit
    unres_res = {
        "source_units": [{"text": "See Table 1 for WMT14 BLEU results.", "page_no": 1, "doc_id": "d1", "source_path": str(pdf_file)}],
        "document_schema": {"unresolved_table_references": ["Table 1"]},
    }
    recovered = hr._recover_unresolved_tables_with_vision(
        {"query": "Compare Table 1 BLEU scores", "pdf_path": str(pdf_file), "pdf_paths": [str(pdf_file)]},
        unres_res,
        {"gemini": {"online": True}},
    )
    assert vision_calls["n"] == 1
    assert any(u.get("extraction_method") == "table_vision_gemini" for u in recovered["source_units"])

    # 6. PLANNER_LLM_HIGH_COMPLEXITY_ONLY skips Gemini Planner for single-doc MEDIUM query, keeps it for HIGH / multi-PDF
    from core import graph as graph_mod

    planner_llm_calls = {"n": 0}
    monkeypatch.setattr(settings, "PLANNER_LLM_HIGH_COMPLEXITY_ONLY", True)
    monkeypatch.setattr(settings, "EXECUTION_MODE", "hybrid")
    monkeypatch.setattr(global_llm_client, "generate_json", lambda *a, **kw: (planner_llm_calls.__setitem__("n", planner_llm_calls["n"] + 1), {"sub_queries": ["q1", "q2"], "complexity": "HIGH", "alpha": 0.6, "top_k": 8, "intent": "compare"})[1])

    # Single-PDF MEDIUM query -> 0 Gemini planner calls!
    graph_mod.orchestrator_router_node(
        {"query": "Giải thích chi tiết cơ chế attention và phương pháp huấn luyện trong bài báo này", "pdf_paths": [str(pdf_file)]},
        execution_mode="hybrid",
    )
    assert planner_llm_calls["n"] == 0

    # Multi-PDF comparative query -> calls Gemini Planner for max accuracy!
    graph_mod.orchestrator_router_node(
        {"query": "So sánh Transformer và ConvS2S trên hai tài liệu", "pdf_paths": [str(pdf_file), str(tmp_path / "other.pdf")]},
        execution_mode="hybrid",
    )
    assert planner_llm_calls["n"] == 1
