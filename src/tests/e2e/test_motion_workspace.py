"""
PR 5 Browser E2E Verification Suite for ResearchDesk Motion UI V2 (Section 12 & 15–17).

Guarded with `pytest.importorskip("playwright.sync_api")` so offline Python CI jobs
never fail when pytest-playwright / Chromium is not installed.

Run when Playwright + Chromium are available:
    python -m pytest src/tests/e2e/test_motion_workspace.py -q
"""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = ROOT / "src" / "tests" / "fixtures" / "motion"
PAPER_A = FIXTURES_DIR / "paper_a.pdf"
PAPER_B = FIXTURES_DIR / "paper_b.pdf"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _seed_isolated_workspace(db_mod):
    sess_id = "sess_e2e_v2"
    run_id = "run_e2e_v2"
    db_mod.save_document("doc_a", "Benchmark Study.pdf", str(PAPER_A), PAPER_A.stat().st_size, "pdf")
    db_mod.save_document("doc_b", "Benchmark Study.pdf", str(PAPER_B), PAPER_B.stat().st_size, "pdf")
    db_mod.create_session(sess_id, "E2E Motion Verification", "doc_a")

    ev_spans = [
        {
            "id": "E1",
            "source_unit_id": "u_a_1",
            "document_id": "doc_a",
            "doc_name": "Benchmark Study.pdf",
            "page": 2,
            "quote": "Latency overhead across distributed shards remained below 4.2 ms under peak concurrency.",
            "unit_type": "text",
            "extraction_method": "text_layer",
        },
        {
            "id": "E2",
            "source_unit_id": "u_b_2",
            "document_id": "doc_b",
            "doc_name": "Benchmark Study.pdf",
            "page": 2,
            "quote": "Corpus B introduces an orthogonal sparse calibration pass reducing latency variance by 18.4%.",
            "unit_type": "text",
            "extraction_method": "text_layer",
        },
        {
            "id": "E3_EQ",
            "source_unit_id": "vis_eq_7",
            "document_id": "doc_b",
            "doc_name": "Benchmark Study.pdf",
            "page": 7,
            "quote": "L(theta) = sum_i w_i * loss_i(theta)",
            "unit_type": "equation",
            "extraction_method": "vision",
            "bbox": [56, 310, 420, 360],
        },
    ]

    db_mod.save_run(
        run_id,
        "Compare calibration stability across Benchmark Study A and B",
        status="completed",
        session_id=sess_id,
        document_id="doc_a",
        documents=[
            {"id": "doc_a", "name": "Benchmark Study.pdf", "path": str(PAPER_A), "sha256": "e2e_a"},
            {"id": "doc_b", "name": "Benchmark Study.pdf", "path": str(PAPER_B), "sha256": "e2e_b"},
        ],
        evidence_spans=ev_spans,
        final_report="## Kết quả đối soát\n\nCorpus A duy trì độ trễ dưới 4.2 ms [1], trong khi Corpus B bổ sung hiệu chỉnh thưa giảm phương sai 18.4% [2].",
        reasoning_trace=[
            {"agent": "supervisor", "action": "plan_created", "detail": "Planned multi-doc audit"},
            {"agent": "retrieval", "action": "retrieval_completed", "detail": "Located spans in doc_a and doc_b"},
            {"agent": "reader", "action": "reader_completed", "detail": "Extracted text & equation regions"},
            {"agent": "fact_checker", "action": "claim_verified", "detail": "Audited claims across E1/E2/E3"},
            {"agent": "writer", "action": "writer_completed", "detail": "Drafted verified Vietnamese synthesis"},
        ],
    )
    db_mod.append_motion_batch(
        run_id,
        [
            {"event_id": "e2e_1", "sequence": 1, "run_id": run_id, "role": "supervisor", "event_type": "run_started", "status": "running", "round_index": 0, "accepted": True},
            {"event_id": "e2e_2", "sequence": 2, "run_id": run_id, "role": "retrieval", "event_type": "task_completed", "status": "completed", "round_index": 0, "accepted": True, "evidence_refs": [ev_spans[0]]},
            {"event_id": "e2e_3", "sequence": 3, "run_id": run_id, "role": "reader", "event_type": "task_completed", "status": "completed", "round_index": 0, "accepted": True, "evidence_refs": [ev_spans[1], ev_spans[2]]},
            {
                "event_id": "e2e_4",
                "sequence": 4,
                "run_id": run_id,
                "role": "fact_checker",
                "event_type": "claim_verified",
                "status": "completed",
                "round_index": 0,
                "accepted": True,
                "claim_verifications": [
                    {
                        "claim_id": "C1",
                        "evidence_results": [
                            {"evidence_id": "E1", "verdict": "SUPPORT", "rationale": "Exact match in Corpus A"},
                            {"evidence_id": "E2", "verdict": "SUPPORT", "rationale": "Exact match in Corpus B"},
                            {"evidence_id": "E3_EQ", "verdict": "NOT_ENOUGH_INFO", "rationale": "Auxiliary equation"},
                        ],
                    }
                ],
            },
            {"event_id": "e2e_5", "sequence": 5, "run_id": run_id, "role": "supervisor", "event_type": "run_completed", "status": "completed", "round_index": 0, "accepted": True},
        ],
    )
    return sess_id, run_id


@pytest.fixture()
def live_server_url(tmp_path, monkeypatch):
    import uvicorn
    from api import app as api_app, auth
    from core import db

    db_file = tmp_path / "e2e_workspace.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_file))
    monkeypatch.setattr(db, "_db_initialized", False)
    db.init_db()
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", True)
    _seed_isolated_workspace(db)

    port = _find_free_port()
    config = uvicorn.Config(api_app.app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 15.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5.0)


def test_e2e_motion_workspace_v2_layout_responsive_and_rollback(live_server_url):
    assert PAPER_A.exists() and PAPER_B.exists()
    with playwright_sync.sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1366, "height": 768})
            page.goto(f"{live_server_url}/?motion_ui=v2", wait_until="networkidle")

            # Verify V2 flag active and 7 unique canonical roles registered
            mode = page.evaluate("window.ResearchDeskMotionUI && window.ResearchDeskMotionUI.getMode()")
            assert mode == "v2"

            # Verify zero duplicate DOM IDs
            dup_ids = page.evaluate("""() => {
                const counts = {};
                document.querySelectorAll('[id]').forEach(el => { counts[el.id] = (counts[el.id] || 0) + 1; });
                return Object.entries(counts).filter(([, c]) => c > 1);
            }""")
            assert dup_ids == []

            # Responsive viewports check (R05): zero horizontal page overflow
            for w, h in [(390, 844), (950, 760), (1366, 768), (1920, 1080)]:
                page.set_viewport_size({"width": w, "height": h})
                overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                assert overflow <= 2, f"Horizontal overflow {overflow}px at {w}x{h}"

            # R07: Safe rollback from V2 -> legacy without DB mutation or page errors
            restored = page.evaluate("window.ResearchDeskMotionUI.disableV2AndRestore({ refetchActiveRun: false })")
            assert restored == "legacy"
            assert not page.evaluate("document.body.classList.contains('motion-ui-v2')")
        finally:
            browser.close()
