# -*- coding: utf-8 -*-
"""
Verification suite for Wave 30 Real-Time PDF Theatre Live Progress:
  - `ResearchRunService` exposes live per-step `live_progress` during `status="processing"`
    with real PDF pages, bounding boxes, parallel `dispatched_tasks`, `next_active_roles`,
    and reflection `round_index`, without prematurely persisting `verified_claims` or `final_report`.
  - `GET /api/runs/{run_id}` surfaces `live_progress` while `processing` and persists compact
    `live_pdf_snapshot` metadata on `reasoning_trace` entries for trace-driven Replay.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from api import app as api_module, auth, research_runs as service_module
from core import db


def test_live_progress_emits_real_targets_parallel_tasks_and_reflection_while_processing(monkeypatch, tmp_path):
    db_file = tmp_path / "live_theatre.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_file))
    db.init_db()
    monkeypatch.setattr(auth, "_sessions", {})
    monkeypatch.setattr(auth, "AUTH_SECRET_PASSWORD", "theatre-test-pw")
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", False)

    pdf_path = tmp_path / "sample_paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")
    db.save_document("doc_sample", "sample_paper.pdf", str(pdf_path), pdf_path.stat().st_size)

    step1_done, release_step2, step2_done, release_finish = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    class StagedLiveGraph:
        async def astream(self, state, stream_mode):
            # Step 1: Supervisor dispatches 2 parallel retrieval tasks
            yield {
                "supervisor_hub_node": {
                    "pending_tasks": [
                        {
                            "task_id": "t_ret_1",
                            "role": "retrieval",
                            "objective": "Find Table 2 metrics",
                            "metadata": {"target_doc_id": str(pdf_path), "target_query": "Table 2"},
                        },
                        {
                            "task_id": "t_ret_2",
                            "role": "reader",
                            "objective": "Parse Equation 1",
                            "metadata": {"target_doc_id": str(pdf_path), "target_query": "Equation 1"},
                        },
                    ],
                    "reasoning_trace": [{"agent": "supervisor", "action": "supervisor_hub_dispatched"}],
                }
            }
            step1_done.set()
            await release_step2.wait()

            # Step 2: Retrieval + Reader yields real page 8 bbox + reflection round 1
            yield {
                "reader_node": {
                    "retry_count": 1,
                    "source_units": [
                        {
                            "id": "u_p8",
                            "doc_id": "sample_paper.pdf",
                            "source_path": str(pdf_path),
                            "page_no": 8,
                            "bbox": [42.0, 110.0, 510.0, 240.0],
                            "unit_type": "table",
                            "extraction_method": "table_vector_grid",
                            "text": "Table 2: TD3 annualized return is 21.40% vs DJIA 10.61%.",
                        }
                    ],
                    "reasoning_trace": [{"agent": "reader", "action": "gpu_finetune_reader_completed"}],
                }
            }
            step2_done.set()
            await release_finish.wait()

            # Step 3: Writer completes
            yield {
                "writer_node": {
                    "final_report": "# Report\n\nTD3 achieves 21.40% vs DJIA 10.61% [1].",
                    "verified_claims": [{"id": "c1", "text": "TD3 achieves 21.40%.", "status": "SUPPORT"}],
                    "evidence_spans": [
                        {
                            "id": "s1",
                            "source_unit_id": "u_p8",
                            "doc_id": "sample_paper.pdf",
                            "page_no": 8,
                            "quote": "TD3 annualized return is 21.40% vs DJIA 10.61%.",
                        }
                    ],
                    "reasoning_trace": [{"agent": "writer", "action": "writer_completed"}],
                }
            }

    monkeypatch.setattr(service_module, "build_research_rag_graph", lambda **kwargs: StagedLiveGraph())

    async def run_case():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="https://workspace.test") as client:
            login_res = await client.post("/api/auth/login", json={"password": "theatre-test-pw"})
            assert login_res.status_code == 200
            resp = await client.post(
                "/api/runs",
                json={"query": "Compare TD3 vs DJIA", "document_ids": ["doc_sample"], "mode": "cpu_min"},
            )
            assert resp.status_code in (200, 202)
            run_id = resp.json()["id"]

            # Wait for step 1 (supervisor parallel dispatch) -> poll while STILL processing!
            await asyncio.wait_for(step1_done.wait(), 5)
            await asyncio.sleep(0.05)
            p1 = (await client.get(f"/api/runs/{run_id}")).json()
            assert p1["status"] == "processing"
            assert p1["verified_claims"] == []
            assert p1["final_report"] == ""
            lp1 = p1["live_progress"]
            assert lp1 is not None
            assert lp1["status"] == "processing"
            assert set(lp1["next_active_roles"]) == {"retrieval", "reader"}
            assert len(lp1["dispatched_tasks"]) == 2
            assert lp1["dispatched_tasks"][0]["catalog_id"] == "doc_sample"

            # Release step 2 (reader returns real Page 8 table bbox on round 1) -> poll while STILL processing!
            release_step2.set()
            await asyncio.wait_for(step2_done.wait(), 5)
            await asyncio.sleep(0.05)
            p2 = (await client.get(f"/api/runs/{run_id}")).json()
            assert p2["status"] == "processing"
            lp2 = p2["live_progress"]
            assert lp2["round_index"] == 1
            assert 8 in lp2["pages"]
            assert any(t["page"] == 8 and t["bbox"] == [42.0, 110.0, 510.0, 240.0] and t["catalog_id"] == "doc_sample" for t in lp2["targets"])
            assert lp2["stats"]["source_units_count"] == 1
            assert lp2["next_active_roles"] == ["summarizer"]

            # Release completion
            release_finish.set()
            task = api_module.research_runs.tasks.get(run_id)
            if task:
                await asyncio.wait_for(task, 5)
            done = (await client.get(f"/api/runs/{run_id}")).json()
            assert done["status"] == "completed"
            assert done["live_progress"]["status"] == "completed"
            # Verify persisted live_pdf_snapshot exists on reasoning_trace for trace-driven Replay
            snaps = [e.get("live_pdf_snapshot") for e in done["reasoning_trace"] if isinstance(e, dict) and e.get("live_pdf_snapshot")]
            assert len(snaps) >= 2
            assert any(s.get("round_index") == 1 and 8 in (s.get("pages") or []) for s in snaps)

    asyncio.run(run_case())
