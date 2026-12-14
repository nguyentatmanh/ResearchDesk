"""Integration & regression tests for Batch 1-3 selective ports from origin/main onto tatmanh."""

from __future__ import annotations

import io
import logging


def test_prose_style_sanitizes_numeric_and_text_loops_and_preserves_tables():
    from agents.agent3_summarizer.components.prose_style import (
        build_adaptive_generation_prompt,
        has_repetition_loop,
        sanitize_answer_prose,
    )

    loop_text = "Kết quả bảng tổng hợp là 1586 (1586 = 492 + 268 + 90 + 40 + 40 + 40 + 40 + 40 + 40"
    assert has_repetition_loop(loop_text) is True
    cleaned = sanitize_answer_prose(loop_text)
    assert "+ 40 + 40 + 40" not in cleaned
    assert cleaned.count("(") == cleaned.count(")")

    sys_prompt, user_prompt, _max_toks, is_vi = build_adaptive_generation_prompt(
        "Trích xuất toàn bộ Bảng 1 trong tài liệu",
        "[1] Table 1 data",
    )
    assert is_vi is True
    assert "GIỮ NGUYÊN 100% TẤT CẢ CÁC CỘT VÀ HÀNG" in user_prompt
    assert "Nghiên cứu" in sys_prompt


def test_sympy_solver_resolves_sandboxed_blocks():
    from utils.sympy_solver import resolve_sympy_blocks

    raw = "Giải phương trình: [SYMPY] x = Symbol('x', positive=True); result = solve(x**2 - 9, x) [/SYMPY]"
    resolved, results = resolve_sympy_blocks(raw)
    assert len(results) == 1
    assert "3" in resolved
    assert "[SYMPY]" not in resolved


def test_figure_reader_rapidocr_and_latexocr_fail_soft(monkeypatch, tmp_path):
    import core.figure_reader as fr

    monkeypatch.setattr(fr, "_get_rapidocr", lambda: None)
    monkeypatch.setattr(fr, "_get_latexocr", lambda: None)
    assert fr._recognize_rapidocr(b"not-a-png") == ""
    dummy_pdf = tmp_path / "dummy.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    assert fr.extract_page_latex_equations(str(dummy_pdf), page_no=1) == []
    assert fr._is_clean_latex(r"\frac{a+b}{2} = c") is True
    assert fr._is_clean_latex("giai doan 1 quang duong = 10") is False


def test_ring_buffer_logger_and_api_log_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    from api import auth as api_auth
    from api.app import app
    from utils.logger import logger, ring_buffer_handler

    ring_buffer_handler.clear()
    logger.info("[Supervisor] run_batch2_test dispatched successfully")
    logger.warning("[API] run_batch2_test sample warning")

    recent = ring_buffer_handler.get_recent(limit=50, run_id="run_batch2_test")
    assert len(recent) >= 2
    assert any(e["component"] == "SUPERVISOR" for e in recent)

    monkeypatch.setattr(api_auth, "AUTH_SECRET_PASSWORD", "batch2-test-secret")
    with TestClient(app) as client:
        # Must remain protected by workspace auth when unauthenticated
        assert client.get("/api/logs/recent").status_code == 401
        login_res = client.post("/api/auth/login", json={"password": "batch2-test-secret"})
        assert login_res.status_code == 200

        r_recent = client.get("/api/logs/recent", params={"run_id": "run_batch2_test"})
        assert r_recent.status_code == 200
        body = r_recent.json()
        assert len(body["logs"]) >= 2
        assert body["counts"]["total"] >= 2

        r_snap = client.get("/api/logs/snapshot")
        assert r_snap.status_code == 200
        snap = r_snap.json()
        assert "system" in snap and "log_counts" in snap

        r_redirect = client.get("/web/log", follow_redirects=False)
        assert r_redirect.status_code == 307
        assert r_redirect.headers["location"] == "/log/"

        r_page = client.get("/log/")
        assert r_page.status_code == 200
        assert "ResearchDesk Terminal" in r_page.text

        r_clear = client.post("/api/logs/clear")
        assert r_clear.status_code == 200


def test_scout_agent_uses_openalex_fallback_when_arxiv_empty(monkeypatch, tmp_path):
    import agents.agent0_scout.node as scout_node_mod

    fake_pdf = tmp_path / "fake_oa.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    monkeypatch.setattr(
        scout_node_mod,
        "analyze_intent",
        lambda _q: {
            "decision": "SEARCH",
            "domain": "STEM",
            "academic_query": "quantum error correction",
            "perspectives": [{"angle": "Core", "query": "quantum error correction"}],
        },
    )
    monkeypatch.setattr(scout_node_mod, "search_arxiv_papers", lambda *a, **kw: [])
    monkeypatch.setattr(
        scout_node_mod,
        "search_openalex_academic_papers",
        lambda _q, max_results=3: [
            {
                "doc_id": "openalex_deadbeef",
                "title": "Surface codes for quantum error correction",
                "year": 2024,
                "local_pdf_path": str(fake_pdf),
                "url": "https://openalex.org/W123456",
            }
        ],
    )
    gemini_called = {"count": 0}
    monkeypatch.setattr(
        scout_node_mod,
        "search_gemini_academic_papers",
        lambda *a, **kw: (gemini_called.__setitem__("count", gemini_called["count"] + 1) or []),
    )

    agent = scout_node_mod.ScoutAgent(auto_scout=True)
    out = agent.run({"query": "quantum error correction"})
    assert out.get("scout_decision") == "success"
    assert gemini_called["count"] == 0
    assert any("OpenAlex" in str(t) for t in (out.get("reasoning_trace") or []))


def test_kaggle_ssh_fallback_tunnel_parses_pinggy_url(monkeypatch):
    import shutil
    import subprocess

    import kaggle.run_kaggle as rk

    class FakeProc:
        def __init__(self):
            self.stdout = io.StringIO("Allocated port 80\nhttps://demo123.a.free.pinggy.link\n")
            self._terminated = False

        def poll(self):
            return None

        def terminate(self):
            self._terminated = True

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ssh" if name == "ssh" else None)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakeProc())

    url, proc = rk._open_ssh_fallback_tunnel(port=8000)
    assert url == "https://demo123.a.free.pinggy.link"
    assert proc is not None
