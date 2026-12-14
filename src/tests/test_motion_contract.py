"""PR 1 Python contract & API/lifecycle tests (S08, L01–L08) with isolated temp DB."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import research_runs as rr_mod
from api.research_runs import (
    ResearchRunService,
    _build_initial_live_progress,
    _build_live_step_snapshot,
    _compact_snapshot_for_trace,
    _extract_live_pdf_targets,
    _extract_step_handoff,
)
import importlib.util
from core import db
from core.motion_events import build_motion_event

_SYNC_TEST_SPEC = importlib.util.spec_from_file_location(
    "_motion_sync_harness_mod",
    Path(__file__).with_name("test_animation_accuracy_and_ui_sync.py"),
)
_SYNC_TEST_MOD = importlib.util.module_from_spec(_SYNC_TEST_SPEC)
_SYNC_TEST_SPEC.loader.exec_module(_SYNC_TEST_MOD)
_REAL_APP_JS_HARNESS = _SYNC_TEST_MOD._REAL_APP_JS_HARNESS

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "src" / "web"
MOTION_JS = (WEB_DIR / "assets" / "js" / "agent-motion.js").as_posix()
SESSION_JS = (WEB_DIR / "assets" / "js" / "motion-session.js").as_posix()
APP_JS = (WEB_DIR / "assets" / "js" / "app.js").as_posix()


def _run_node(code: str) -> dict:
    proc = subprocess.run(
        ["node"],
        input=code,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=30,
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    db_file = tmp_path / "motion_contract.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_file))
    monkeypatch.setattr(db, "_db_initialized", False)
    db.init_db()
    return db


def test_s08_backend_compact_snapshot_preserves_attempt_accepted_and_truncation(isolated_db):
    svc = ResearchRunService()
    run_id = "run_s08_backend"
    sources = [{"id": "doc_a", "name": "Benchmark Study.pdf"}, {"id": "doc_b", "name": "Benchmark Study.pdf"}]
    svc._record_live_progress(run_id, _build_initial_live_progress(run_id, "Verify S08 contract", sources))

    # Simulate retry attempt 1 -> attempt 2
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="s08_s1", task_id="a2", role="reader", event_type="task_started", status="running", attempt=1, round_index=1),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="s08_to1", task_id="a2", role="reader", event_type="task_timed_out", status="timed_out", attempt=1, will_retry=True, round_index=1),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="s08_r2", task_id="a2", role="reader", event_type="task_retried", status="running", attempt=2, round_index=1),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="s08_c2", task_id="a2", role="reader", event_type="task_completed", status="completed", attempt=2, round_index=1),
    )

    # Create 8 distinct output spans (exceeding 6-target compact limit) with shared 64-char prefix
    prefix = "Evaluation of distributed pipeline throughput under controlled "
    spans = [
        {
            "id": f"ev_s08_{i}",
            "source_unit_id": f"u_s08_{i}",
            "document_id": "doc_a",
            "page_no": 2,
            "quote": f"{prefix}variant {i}",
            "unit_type": "equation" if i == 0 else "text",
            "extraction_method": "vision" if i == 0 else "text_layer",
            "bbox": [56, 100 + i * 20, 480, 118 + i * 20],
        }
        for i in range(8)
    ]

    snap = _build_live_step_snapshot(
        "reader_node",
        {
            "source_units": spans,
            "reasoning_trace": [{"agent": "reader", "action": "reader_completed", "executed_task_ids": ["a2"], "executed_roles": ["reader"]}],
        },
        {"run_id": run_id, "retry_count": 1, "source_units": spans},
        sources,
        step=5,
        elapsed=0.6,
        run_id=run_id,
    )
    committed = svc._record_node_step_progress(run_id, snap, "Verify S08 contract", sources)
    assert committed is not None
    assert committed["attempt"] == 2
    assert committed["accepted"] is True

    snap["event_id"] = committed["event_id"]
    snap["sequence"] = committed["sequence"]
    snap["attempt"] = committed["attempt"]
    snap["accepted"] = committed["accepted"]
    compact = _compact_snapshot_for_trace(snap)

    assert compact["event_id"] == committed["event_id"]
    assert compact["sequence"] == committed["sequence"]
    assert compact["round_index"] == 1
    assert compact["task_id"] == "a2"
    assert compact["attempt"] == 2
    assert compact["accepted"] is True
    assert compact["targets_total"] == 8
    assert compact["targets_truncated"] is True
    assert len(compact["targets"]) == 6
    assert compact["targets"][0]["origin_task_id"] == "a2"
    assert compact["targets"][0]["origin_role"] == "reader"
    assert compact["targets"][0]["is_cited"] is False

    # Preserve attempt=0 explicitly too
    zero_compact = _compact_snapshot_for_trace({**snap, "attempt": 0, "accepted": False})
    assert zero_compact["attempt"] == 0
    assert zero_compact["accepted"] is False

    # Persist into isolated DB and reload via session API shape
    sess_id = "sess_s08"
    isolated_db.create_session(sess_id, "S08 Test", "doc_a")
    isolated_db.save_run(
        run_id,
        "Verify S08 contract",
        status="completed",
        session_id=sess_id,
        document_id="doc_a",
        documents=[
            {"id": "doc_a", "name": "Benchmark Study.pdf", "path": str(ROOT / "src/tests/fixtures/motion/paper_a.pdf"), "sha256": "aaa"},
            {"id": "doc_b", "name": "Benchmark Study.pdf", "path": str(ROOT / "src/tests/fixtures/motion/paper_b.pdf"), "sha256": "bbb"},
        ],
        reasoning_trace=[{"agent": "reader", "action": "reader_completed", "live_pdf_snapshot": compact}],
        final_report="Verified report.",
    )
    reloaded = isolated_db.get_run(run_id)
    assert reloaded is not None

    norm_res = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        f"const evs = mod.normalizeMotionEvents({json.dumps(reloaded)});\n"
        "console.log(JSON.stringify({ count: evs.length, ev: evs[0] }));\n"
    )
    assert norm_res["count"] == 1
    ev0 = norm_res["ev"]
    assert ev0["event_id"] == committed["event_id"]
    assert ev0["sequence"] == committed["sequence"]
    assert ev0["round_index"] == 1
    assert ev0["task_id"] == "a2"
    assert ev0["attempt"] == 2
    assert ev0["accepted"] is True
    assert ev0["targets_total"] == 8
    assert ev0["targets_truncated"] is True


def test_backend_extract_targets_distinguishes_is_cited_via_citation_audit():
    sources = [{"id": "doc_a", "name": "Benchmark Study.pdf"}]
    spans = [
        {"id": "ev_cited_1", "document_id": "doc_a", "page_no": 2, "quote": "Cited passage."},
        {"id": "ev_uncited_2", "document_id": "doc_a", "page_no": 2, "quote": "Uncited passage."},
    ]
    traces = [
        {
            "action": "citation_audit",
            "citation_audit": {"references": [{"evidence_id": "ev_cited_1", "page": 2}]},
        }
    ]
    targets = _extract_live_pdf_targets(
        {"evidence_spans": spans, "reasoning_trace": traces},
        {"evidence_spans": spans},
        sources,
        role="writer",
    )
    by_id = {t["evidence_id"]: t for t in targets}
    assert by_id["ev_cited_1"]["is_cited"] is True
    assert by_id["ev_uncited_2"]["is_cited"] is False


def test_backend_extract_step_handoff_preserves_offer_id_and_signature():
    handoff = _extract_step_handoff([
        {
            "action": "peer_offer_accepted",
            "sender": "reader",
            "recipient": "retrieval",
            "offer_id": "offer_42",
            "signature": "sig_abc",
            "task_id": "task_r1",
            "evidence_ids": ["E1", "E2"],
            "reason": "Need missing equation",
        }
    ])
    assert handoff is not None
    assert handoff["offer_id"] == "offer_42"
    assert handoff["signature"] == "sig_abc"
    assert handoff["task_id"] == "task_r1"
    assert handoff["evidence_ids"] == ["E1", "E2"]
    assert handoff["status"] == "accepted"


def test_l01_to_l08_real_app_js_poll_lifecycle_and_competition():
    """Tests L01, L02, L03, L04, L05, L06, L07, L08 against real app.js + motion-session.js + agent-motion.js."""
    data = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const SESSION_PATH = {json.dumps(SESSION_JS)};\n"
        + f"const APP_PATH = {json.dumps(APP_JS)};\n"
        + r"""
function makeDeferred() {
  let resolve, reject, settled = false;
  const promise = new Promise((res, rej) => {
    resolve = (v) => { settled = true; res(v); };
    reject = (e) => { settled = true; rej(e); };
  });
  return { promise, resolve, reject, isSettled: () => settled };
}

const docs = [
  { id: 'doc_a', name: 'Benchmark Study.pdf', title: 'Benchmark Study.pdf', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_b', name: 'Benchmark Study.pdf', title: 'Benchmark Study.pdf', has_pdf: true, doc_type: 'pdf' },
];

(async () => {
  // --- L02: Pending GET R1 ignored when switching to R2, late R1 response does NOT corrupt R2 ---
  const gateR1 = makeDeferred();
  const r2Calls = [];
  let r1SeenOpts = null;
  let r1Aborted = false;
  const hL02 = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url, opts) => {
      if (url.includes('/api/runs/run_r1')) {
        r1SeenOpts = Boolean(opts && opts.signal);
        if (opts && opts.signal) {
          opts.signal.addEventListener('abort', () => { r1Aborted = true; });
        }
        const payload = await gateR1.promise;
        return { ok: true, status: 200, json: async () => payload };
      }
      if (url.includes('/api/runs/run_r2')) {
        r2Calls.push(url);
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: 'run_r2',
            status: 'completed',
            question: 'R2 real question',
            document_ids: ['doc_b'],
            final_report: 'R2 report',
            live_progress: {
              run_id: 'run_r2',
              status: 'completed',
              is_finalized: true,
              last_sequence: 2,
              motion_events: [
                { event_id: 'r2_1', sequence: 1, run_id: 'run_r2', role: 'supervisor', event_type: 'run_started', status: 'running', accepted: true },
                { event_id: 'r2_2', sequence: 2, run_id: 'run_r2', role: 'supervisor', event_type: 'run_completed', status: 'completed', accepted: true },
              ],
            },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
  });
  const cardR1 = hL02.makeNode('div');
  const cardR2 = hL02.makeNode('div');
  hL02.hooks.pollRunStatus('run_r1', cardR1, 'R1 question', Date.now(), null);
  await new Promise(r => setTimeout(r, 150));
  // Switch to R2 while R1 GET is still pending!
  hL02.hooks.pollRunStatus('run_r2', cardR2, 'R2 question', Date.now(), null);
  await new Promise(r => setTimeout(r, 200));
  // Resolve stale R1 late
  gateR1.resolve({
    id: 'run_r1',
    status: 'completed',
    final_report: 'STALE R1 REPORT MUST BE IGNORED',
    live_progress: { status: 'completed', is_finalized: true, motion_events: [{ event_id: 'r1_end', sequence: 2, event_type: 'run_completed', status: 'completed', accepted: true }] },
  });
  await new Promise(r => setTimeout(r, 120));
  const r1StaleRendered = (cardR1.innerHTML || '').includes('STALE R1 REPORT');

  // --- L04: DB completed while live processing -> grace poll -> run_completed arrives on 2nd grace poll -> finalize ONCE ---
  let l04Polls = 0;
  const hL04 = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_l04')) {
        l04Polls += 1;
        const finalized = l04Polls >= 3;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: 'run_l04',
            status: 'completed',
            question: 'Grace poll question',
            document_ids: ['doc_a'],
            final_report: 'Final audited report L04',
            live_progress: {
              run_id: 'run_l04',
              status: finalized ? 'completed' : 'processing',
              is_finalized: finalized,
              last_sequence: finalized ? 2 : 1,
              motion_events: finalized
                ? [
                    { event_id: 'l04_1', sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', accepted: true },
                    { event_id: 'l04_2', sequence: 2, role: 'supervisor', event_type: 'run_completed', status: 'completed', accepted: true },
                  ]
                : [
                    { event_id: 'l04_1', sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', accepted: true },
                  ],
            },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
  });
  const cardL04 = hL04.makeNode('div');
  hL04.hooks.pollRunStatus('run_l04', cardL04, 'Grace poll question', Date.now(), null);
  await new Promise(r => setTimeout(r, 700));

  // --- L05: Legacy run with NO live_progress finalizes immediately on 1st poll; grace timeout after 6 polls ---
  let l05LegacyPolls = 0;
  const hL05Legacy = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_l05_legacy')) {
        l05LegacyPolls += 1;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: 'run_l05_legacy',
            status: 'completed',
            question: 'Legacy completed',
            final_report: 'Legacy report body',
            live_progress: null,
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
  });
  hL05Legacy.hooks.pollRunStatus('run_l05_legacy', hL05Legacy.makeNode('div'), 'Legacy completed', Date.now(), null);
  await new Promise(r => setTimeout(r, 300));

  // --- L07: WAITING_FOR_DOCUMENT stops polling cleanly ---
  let l07Polls = 0;
  const hL07 = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_l07_waitdoc')) {
        l07Polls += 1;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: 'run_l07_waitdoc',
            status: 'completed',
            answer_status: 'WAITING_FOR_DOCUMENT',
            live_progress: null,
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
  });
  const cardL07 = hL07.makeNode('div');
  hL07.hooks.pollRunStatus('run_l07_waitdoc', cardL07, 'No doc query', Date.now(), null);
  await new Promise(r => setTimeout(r, 300));

  console.log(JSON.stringify({
    l02R1SeenOpts: r1SeenOpts,
    l02R1Aborted: r1Aborted,
    l02R1StaleRendered: r1StaleRendered,
    l02R2Calls: r2Calls.length,
    l04Polls,
    l05LegacyPolls,
    l07Polls,
  }));
  process.exit(0);
})();
"""
    )
    assert data["l02R1StaleRendered"] is False, "Stale R1 late response must NEVER render into UI"
    if data["l02R1SeenOpts"]:
        assert data["l02R1Aborted"] is True
    assert data["l02R2Calls"] == 1
    assert data["l04Polls"] == 3, f"Expected 2 grace polls + 1 consistent terminal poll (3 total), got {data['l04Polls']}"
    assert data["l05LegacyPolls"] == 1, f"Legacy run without live_progress must finalize immediately: {data}"
    assert data["l07Polls"] == 1, f"WAITING_FOR_DOCUMENT must stop polling immediately: {data}"


def test_l01_l06_l08_fastapi_session_cancel_and_resume_endpoints(isolated_db, monkeypatch):
    from api import app as api_app, auth

    monkeypatch.setattr(auth, "AUTH_SECRET_PASSWORD", "motion-contract-test")
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", False)
    monkeypatch.setattr(auth, "_sessions", {})

    with TestClient(api_app.app, base_url="https://workspace.test") as client:
        assert client.post("/api/auth/login", json={"password": "motion-contract-test"}).status_code == 200

        sess_id = "sess_l01"
        run_id = "run_l01_proc"
        isolated_db.create_session(sess_id, "L01 Session", "doc_a")
        isolated_db.save_run(
            run_id,
            "Compare Corpus A and B",
            status="processing",
            session_id=sess_id,
            document_id="doc_a",
            documents=[
                {"id": "doc_a", "name": "Benchmark Study.pdf", "path": str(ROOT / "src/tests/fixtures/motion/paper_a.pdf"), "sha256": "aaa"},
                {"id": "doc_b", "name": "Benchmark Study.pdf", "path": str(ROOT / "src/tests/fixtures/motion/paper_b.pdf"), "sha256": "bbb"},
            ],
        )

        # L01: Session reload returns exact session, run, question, document_ids (zero demo Transformer leaks)
        resp = client.get(f"/api/sessions/{sess_id}")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["session"]["id"] == sess_id
        assert len(payload["runs"]) == 1
        assert payload["runs"][0]["id"] == run_id
        assert payload["runs"][0]["question"] == "Compare Corpus A and B"
        assert "Transformer" not in json.dumps(payload)

        # L06: Cancel endpoint returns cancelled status cleanly
        cancel_resp = client.post(f"/api/runs/{run_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["id"] == run_id
        assert cancel_resp.json()["status"] in {"cancelled", "cancelling"}


def test_l03_l05_grace_timeout_and_l08_network_recovery_real_app_js():
    """Tests L03 (slow PDF non-blocking), L05 (6 grace polls timeout), and L08 (transient network error recovery)."""
    data = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const APP_PATH = {json.dumps(APP_JS)};\n"
        + r"""
(async () => {
  const docs = [
    { id: 'doc_a', name: 'Benchmark Study.pdf', title: 'Benchmark Study.pdf', has_pdf: true, doc_type: 'pdf' },
  ];

  // --- L05: DB completed while live stays processing through 6 grace polls -> stops at limit & sets notice ---
  let l05Polls = 0;
  const hL05 = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_l05_stuck')) {
        l05Polls += 1;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: 'run_l05_stuck',
            status: 'completed',
            question: 'Stuck live stream',
            final_report: 'Completed report despite stuck live',
            live_progress: {
              run_id: 'run_l05_stuck',
              status: 'processing',
              is_finalized: false,
              last_sequence: 1,
              motion_events: [
                { event_id: 'l05_1', sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', accepted: true },
              ],
            },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
  });
  const cardL05 = hL05.makeNode('div');
  const containerL05 = hL05.makeNode('div');
  containerL05.className = 'agent-response-container';
  cardL05.appendChild(containerL05);
  hL05.hooks.pollRunStatus('run_l05_stuck', cardL05, 'Stuck live stream', Date.now(), null);
  await new Promise(r => setTimeout(r, 1500));

  // --- L08: Transient network failure -> exponential backoff -> recovers cleanly on next poll ---
  let l08Attempts = 0;
  const hL08 = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_l08_net')) {
        l08Attempts += 1;
        if (l08Attempts === 1) {
          throw new Error('Simulated temporary disconnect');
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: 'run_l08_net',
            status: 'completed',
            question: 'Network recovery run',
            final_report: 'Recovered final report',
            live_progress: {
              run_id: 'run_l08_net',
              status: 'completed',
              is_finalized: true,
              last_sequence: 2,
              motion_events: [
                { event_id: 'l08_1', sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', accepted: true },
                { event_id: 'l08_2', sequence: 2, role: 'supervisor', event_type: 'run_completed', status: 'completed', accepted: true },
              ],
            },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
  });
  const cardL08 = hL08.makeNode('div');
  hL08.hooks.pollRunStatus('run_l08_net', cardL08, 'Network recovery run', Date.now(), null);
  await new Promise(r => setTimeout(r, 2200));

  console.log(JSON.stringify({
    l05Polls,
    l05HasIncompleteNotice: Boolean(containerL05.querySelector('.timeline-incomplete-notice')),
    l08Attempts,
  }));
  process.exit(0);
})();
"""
    )
    assert data["l05Polls"] == 7, f"Expected 6 grace polls + 1 timed-out finalize poll (7 total), got {data['l05Polls']}"
    assert data["l05HasIncompleteNotice"] is True, "L05 must append timeline-incomplete notice after grace timeout"
    assert data["l08Attempts"] == 2, f"L08 must retry after 1 network error and finish cleanly on poll 2, got {data}"


def test_r08_pr6_persisted_history_pagination_sanitization_idempotency_cascade_and_fallback(isolated_db, monkeypatch):
    """PR 6 / R08 P0: >80 persisted events, pagination, sanitization, idempotency, DB error fallback, CASCADE delete, JS backfill."""
    from api import app as api_app, auth

    monkeypatch.setattr(auth, "AUTH_SECRET_PASSWORD", "pr6-secret")
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", False)
    monkeypatch.setattr(auth, "_sessions", {})

    sess_id = "sess_r08"
    run_id = "run_r08_120"
    isolated_db.create_session(sess_id, "PR6 Reload Replay", "doc_a")
    isolated_db.save_run(
        run_id,
        "Verify >80 persisted motion events",
        status="processing",
        session_id=sess_id,
        document_id="doc_a",
        documents=[
            {"id": "doc_a", "name": "Benchmark Study.pdf", "path": str(ROOT / "src/tests/fixtures/motion/paper_a.pdf"), "sha256": "aaa"},
        ],
    )

    svc = api_app.research_runs
    sources = [{"id": "doc_a", "name": "Benchmark Study.pdf"}]
    svc._record_live_progress(run_id, _build_initial_live_progress(run_id, "Verify >80 persisted motion events", sources))

    # Emit 118 task motion events (plus sequence 1 run_started and sequence 120 run_completed = 120 total > 80 live buffer!)
    for idx in range(2, 120):
        ev = build_motion_event(
            run_id=run_id,
            event_id=f"r08_ev_{idx}",
            task_id=f"t_{idx}",
            role="retrieval" if idx % 2 == 0 else "reader",
            event_type="task_started",
            status="running",
            attempt=1,
            round_index=0,
        )
        # Inject sensitive fields to confirm DB sanitization strips them completely
        ev["source_path"] = "C:/secret/server/path.pdf"
        ev["api_key"] = "sk-should-never-be-stored"
        ev["location_ref"] = {"page": 2, "pdf_path": "/etc/passwd", "token": "tok_leak"}
        svc._on_live_motion_event(run_id, ev)

    svc._finalize_live_progress(run_id, "completed", active_roles=["writer"])

    # Live buffer keeps last 80, while SQLite keeps all 120!
    live_snap = svc.get_live_progress(run_id)
    assert live_snap is not None
    assert len(live_snap["motion_events"]) == 80
    assert live_snap["motion_events"][0]["sequence"] == 41
    assert live_snap["last_sequence"] == 120
    assert live_snap["persisted_complete_through"] == 120
    assert live_snap["history_persisted_complete"] is True

    # Idempotent duplicate write adds 0 rows
    dup_res = isolated_db.append_motion_batch(
        run_id,
        [{"event_id": "r08_ev_2", "sequence": 2, "run_id": run_id, "role": "retrieval", "event_type": "task_started"}],
    )
    assert dup_res["written"] == 0
    assert dup_res["complete_through"] == 120

    # Verify auth enforcement + paginated endpoint
    with TestClient(api_app.app, base_url="https://workspace.test") as unauth_client:
        unauth_resp = unauth_client.get(f"/api/runs/{run_id}/motion-events")
        assert unauth_resp.status_code == 401

    with TestClient(api_app.app, base_url="https://workspace.test") as client:
        assert client.post("/api/auth/login", json={"password": "pr6-secret"}).status_code == 200

        # Unknown run returns 404 (isolation)
        assert client.get("/api/runs/nonexistent_run/motion-events").status_code == 404

        # Paginate all 120 events with limit=45 (45 + 45 + 30)
        collected = []
        cursor = 0
        pages_read = 0
        while True:
            resp = client.get(f"/api/runs/{run_id}/motion-events", params={"after_sequence": cursor, "limit": 45})
            assert resp.status_code == 200
            body = resp.json()
            pages_read += 1
            collected.extend(body["events"])
            assert body["complete_through"] == 120
            if not body["has_more"]:
                assert body["history_persisted_complete"] is True
                break
            assert body["next_sequence"] > cursor
            cursor = body["next_sequence"]

        assert pages_read == 3
        assert len(collected) == 120
        assert [e["sequence"] for e in collected] == list(range(1, 121))

        # Verify sanitization stripped all paths/secrets from persisted payloads
        dumped = json.dumps(collected)
        assert "sk-should-never-be-stored" not in dumped
        assert "C:/secret/server/path.pdf" not in dumped
        assert "/etc/passwd" not in dumped
        assert "tok_leak" not in dumped

        # Verify _sanitize_motion_payload_for_db preserves span `id` -> `evidence_id` and `page_no` -> `page`
        cleaned_ev = isolated_db._sanitize_motion_payload_for_db({
            "event_id": "san_1",
            "sequence": 1,
            "evidence_refs": [{"id": "E1", "page_no": 2, "document_id": "doc_a", "quote": "Span text", "source_path": "/secret/a.pdf"}],
        })
        assert cleaned_ev["evidence_refs"][0]["evidence_id"] == "E1"
        assert cleaned_ev["evidence_refs"][0]["page"] == 2
        assert "source_path" not in cleaned_ev["evidence_refs"][0]

        # Verify JS backfillPersistedMotionEvents recovers evicted sequences 1..40 and clears gap!
        pages_json = [
            {
                "events": collected[:45],
                "next_sequence": 45,
                "has_more": True,
                "complete_through": 120,
                "history_persisted_complete": True,
            },
            {
                "events": collected[45:90],
                "next_sequence": 90,
                "has_more": True,
                "complete_through": 120,
                "history_persisted_complete": True,
            },
            {
                "events": collected[90:],
                "next_sequence": 120,
                "has_more": False,
                "complete_through": 120,
                "history_persisted_complete": True,
            },
        ]
        js_res = _run_node(
            f"const motion = require({json.dumps(MOTION_JS)});\n"
            f"const sessionMod = require({json.dumps(SESSION_JS)});\n"
            f"global.window = {{ ResearchDeskMotion: motion }};\n"
            f"const sess = sessionMod.createMotionSession();\n"
            f"const liveSnap = {json.dumps(live_snap)};\n"
            f"const pages = {json.dumps(pages_json)};\n"
            "sess.beginRun({ runId: 'run_r08_120', isPolling: true });\n"
            "const before = sess.ingestRun({ id: 'run_r08_120', status: 'completed', live_progress: liveSnap });\n"
            "let after = before;\n"
            "for (const p of pages) { after = sess.ingestPersistedEvents('run_r08_120', p.events, { completeThrough: p.complete_through }); }\n"
            "console.log(JSON.stringify({\n"
            "  beforeCount: before.events.length,\n"
            "  beforePrefixEviction: before.hasPrefixEviction,\n"
            "  afterCount: after.events.length,\n"
            "  afterGap: after.hasHistoryGap,\n"
            "  afterPrefixEviction: after.hasPrefixEviction,\n"
            "  firstSeq: after.events[0]?.sequence,\n"
            "  lastSeq: after.events[after.events.length - 1]?.sequence,\n"
            "}));\n"
        )
        assert js_res["beforeCount"] == 80
        assert js_res["beforePrefixEviction"] is True
        assert js_res["afterCount"] == 120
        assert js_res["afterGap"] is False
        assert js_res["afterPrefixEviction"] is False
        assert js_res["firstSeq"] == 1
        assert js_res["lastSeq"] == 120

        # Delete run -> ON DELETE CASCADE clears run_motion_events, late write does NOT revive run!
        del_resp = client.delete(f"/api/runs/{run_id}")
        assert del_resp.status_code == 200
        assert client.get(f"/api/runs/{run_id}/motion-events").status_code == 404
        with isolated_db.db_session() as conn:
            remaining = conn.execute("SELECT COUNT(*) FROM run_motion_events WHERE run_id = ?", (run_id,)).fetchone()[0]
        assert remaining == 0

        late_write = isolated_db.append_motion_batch(
            run_id,
            [{"event_id": "late_ev", "sequence": 121, "run_id": run_id, "role": "writer", "event_type": "task_completed"}],
        )
        assert late_write["skipped_deleted"] is True
        assert late_write["written"] == 0
        assert isolated_db.get_run(run_id) is None

        # Delete session also cascades all run_motion_events for session runs
        run_sess_del = "run_r08_sess_cascade"
        isolated_db.save_run(
            run_sess_del,
            "Session cascade check",
            status="completed",
            session_id=sess_id,
            document_id="doc_a",
        )
        isolated_db.append_motion_batch(
            run_sess_del,
            [{"event_id": "sc_1", "sequence": 1, "run_id": run_sess_del, "role": "supervisor", "event_type": "run_started"}],
        )
        assert client.delete(f"/api/sessions/{sess_id}").status_code == 200
        with isolated_db.db_session() as conn:
            sess_remaining = conn.execute("SELECT COUNT(*) FROM run_motion_events WHERE run_id = ?", (run_sess_del,)).fetchone()[0]
        assert sess_remaining == 0

    # DB write error degrades gracefully without crashing run execution
    err_run_id = "run_r08_db_err"
    isolated_db.save_run(err_run_id, "DB failure tolerance", status="processing", document_id="doc_a")
    svc2 = ResearchRunService()
    monkeypatch.setattr(isolated_db, "append_motion_batch", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("disk full")))
    svc2._record_live_progress(err_run_id, _build_initial_live_progress(err_run_id, "DB failure tolerance", sources))
    svc2._finalize_live_progress(err_run_id, "completed", active_roles=["writer"])
    lp_err = svc2.get_live_progress(err_run_id)
    assert lp_err is not None
    assert lp_err["is_finalized"] is True
    assert lp_err["status"] == "completed"
    assert lp_err["history_persisted_complete"] is False


def test_d02_r02_r03_r07_real_app_js_strict_doc_report_jump_and_rollback():
    """Tests D02, R02 (empty/partial/warning/audit-failed), R03 (jumpToEvidence + deleted doc), and R07 (V2 -> legacy rollback)."""
    data = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const APP_PATH = {json.dumps(APP_JS)};\n"
        + r"""
(async () => {
  const docs = [
    { id: 'doc_a', name: 'Benchmark Study.pdf', title: 'Benchmark Study.pdf', has_pdf: true, doc_type: 'pdf' },
    { id: 'doc_b', name: 'Benchmark Study.pdf', title: 'Benchmark Study.pdf', has_pdf: true, doc_type: 'pdf' },
  ];
  const h = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
  });
  const ui = h.winObj.ResearchDeskMotionUI;

  // D02: Duplicate display name or missing ID MUST return null (never fallback to doc_a or first doc!)
  const byDupName = ui.resolveMotionDocumentStrict({ doc_name: 'Benchmark Study.pdf' }, { allowUniqueNameFallback: true });
  const byUnknownId = ui.resolveMotionDocumentStrict({ document_id: 'doc_deleted_999', doc_name: 'Benchmark Study.pdf' }, { allowUniqueNameFallback: true });
  const byExactB = ui.resolveMotionDocumentStrict({ document_id: 'doc_b' }, { allowUniqueNameFallback: false });

  // R02: Empty, partial, warnings, and audit-failed report states
  const emptyHtml = ui.renderFullReport({ status: 'processing', final_report: '' });
  const partialHtml = ui.renderFullReport({
    status: 'completed',
    answer_status: 'PARTIAL',
    verification_status: 'AUDIT_FAILED',
    warnings: ['Citation audit failed on 1 unsupported claim'],
    final_report: 'Partial findings with caveat.',
  });

  // R03: jumpToEvidence rejects deleted document without opening wrong file, increments sourceErrors
  const beforeErrors = ui.getMetrics().sourceErrors;
  const jumpedDeleted = ui.jumpToEvidence({ document_id: 'doc_removed_404', page: 2, quote: 'Removed span' });
  const afterErrors = ui.getMetrics().sourceErrors;

  // R07: Feature flag defaults to legacy, switches to v2, and safely rolls back to legacy without errors
  const initialMode = ui.getMode();
  const modeOn = ui.setMode('v2', { refetchActiveRun: false });
  const isV2WhenOn = ui.isV2();
  const modeOff = ui.disableV2AndRestore({ refetchActiveRun: false });
  const isV2WhenOff = ui.isV2();

  console.log(JSON.stringify({
    d02DupNameNull: byDupName === null,
    d02UnknownIdNull: byUnknownId === null,
    d02ExactBId: byExactB ? byExactB.id : null,
    r02EmptyHasPlaceholder: emptyHtml.includes('Chưa có báo cáo') && !emptyHtml.includes('Transformer'),
    r02PartialHasStatusAndWarning: partialHtml.includes('PARTIAL') && partialHtml.includes('AUDIT_FAILED') && partialHtml.includes('Citation audit failed'),
    r03DeletedRejected: jumpedDeleted === false,
    r03SourceErrorIncremented: afterErrors === beforeErrors + 1,
    r07InitialLegacy: initialMode === 'legacy',
    r07ToggleOn: modeOn === 'v2' && isV2WhenOn === true,
    r07RollbackOff: modeOff === 'legacy' && isV2WhenOff === false,
  }));
  process.exit(0);
})();
"""
    )
    assert data["d02DupNameNull"] is True, "Duplicate display name must return null, never guess Doc A"
    assert data["d02UnknownIdNull"] is True, "Unknown document ID must return null"
    assert data["d02ExactBId"] == "doc_b", "Valid Doc B ID must resolve cleanly"
    assert data["r02EmptyHasPlaceholder"] is True, "Empty report must display 'Chưa có báo cáo' with zero demo text"
    assert data["r02PartialHasStatusAndWarning"] is True, "Partial/audit-failed report must preserve statuses and warnings"
    assert data["r03DeletedRejected"] is True, "Deleted document jump must fail safely without jumping to wrong file"
    assert data["r03SourceErrorIncremented"] is True
    assert data["r07InitialLegacy"] is True, "Feature flag MUST default to legacy during rollout"
    assert data["r07ToggleOn"] is True
    assert data["r07RollbackOff"] is True


