"""Regression suite for all 10 mandatory Animation, Evidence Sync, Multi-PDF, P2P & UI accuracy invariants."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from api import research_runs as research_runs_module
from api.research_runs import (
    ResearchRequest,
    ResearchRunService,
    _build_initial_live_progress,
    _build_live_step_snapshot,
    _compact_snapshot_for_trace,
    _extract_step_handoff,
    _infer_next_active_dispatch,
)
from core import db
from core.agent_executor import AgentTaskExecutor
from core.agent_protocol import AgentTask
from core.config import RunConfig
from core.motion_events import (
    bind_motion_event_emitter,
    build_claim_verifications,
    build_motion_event,
    emit_motion_event,
    resolve_evidence_verdict_map,
)
from core.task_scheduler import get_current_cancel_event

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "src" / "web"
MOTION_JS = (WEB_DIR / "assets" / "js" / "agent-motion.js").as_posix()
APP_JS = WEB_DIR / "assets" / "js" / "app.js"
MOTION_CSS = WEB_DIR / "assets" / "css" / "agent-motion.css"
INDEX_HTML = WEB_DIR / "index.html"


def _run_node(code: str) -> dict:
    proc = subprocess.run(
        ["node"],
        input=code,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=25,
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# 1. Reader must NEVER pull round-robin evidence or unrelated Figure blindly
# ---------------------------------------------------------------------------
def test_01_reader_does_not_steal_random_evidence_or_unrelated_figure():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});
const sb = mod.compileRunToStoryboard({{
  id: 'run_no_round_robin',
  status: 'completed',
  question: 'Check evidence linkage',
  reasoning_trace: [
    {{ agent: 'reader', action: 'reader_completed' }},
    {{ agent: 'reader', action: 'reader_figure_extracted', evidence_ids: ['ev_2'] }}
  ],
  evidence_spans: [
    {{ id: 'ev_1', page_no: 1, doc_id: 'doc_a', quote: 'Unlinked page 1 quote.' }},
    {{ id: 'ev_2', page_no: 5, doc_id: 'doc_a', quote: 'Explicitly linked page 5 quote.' }}
  ],
  figures: [
    {{ figure_id: 'fig_1', page: 3, document_id: 'doc_a', label: 'Figure 1', caption: 'Unrelated chart', bbox: [10, 10, 100, 100] }}
  ]
}});
const readerSteps = sb.steps.filter(s => s.agentKey === 'reader');
console.log(JSON.stringify({{
  unlinked: readerSteps[0] || null,
  linked: readerSteps[1] || null,
}}));
""")
    unlinked = data["unlinked"]
    linked = data["linked"]
    assert unlinked is not None
    assert unlinked["pdfPage"] is None, f"Unlinked reader step stole page: {unlinked}"
    assert unlinked["quote"] is None, f"Unlinked reader step stole quote: {unlinked}"
    assert unlinked.get("figureBox") is None, f"Unlinked reader step stole Figure: {unlinked}"
    assert "Đang xử lý evidence" in unlinked["excerpt"]

    assert linked is not None
    assert linked["pdfPage"] == 5
    assert "Explicitly linked page 5 quote" in (linked["quote"] or "")


# ---------------------------------------------------------------------------
# 2. Multi-PDF same page (page 1) -> 2 distinct chips & zero cross-doc leak
# ---------------------------------------------------------------------------
def test_02_multi_pdf_same_page_preserves_distinct_quotes_and_chips():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

// Minimal DOM shim for InlineLiveMotionStage chip rendering
function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    _html: '',
    _text: '',
    _attrs: {{}},
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f === undefined) {{ if (el._classes.has(c)) el._classes.delete(c); else el._classes.add(c); }} else if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute(k, v) {{ el._attrs[k] = String(v); }},
    getAttribute(k) {{ return el._attrs[k] || null; }},
    addEventListener() {{}},
    closest() {{ return null; }},
    querySelector(sel) {{
      if (sel === '.inline-live-stage') return el._stage || (el._stage = makeEl('div'));
      if (sel === '.ils-evidence-chips') return el._chips || (el._chips = makeEl('div'));
      if (sel === '.ils-status-badge') return el._sb || (el._sb = makeEl('span'));
      if (sel === '.ils-status-label') return el._sl || (el._sl = makeEl('span'));
      if (sel === '.ils-hub-mode') return el._hm || (el._hm = makeEl('span'));
      if (sel === '.ils-round-pill') return el._rp || (el._rp = makeEl('span'));
      if (sel === '.ils-handoff-arc') return el._ha || (el._ha = makeEl('span'));
      if (sel === '.ils-step-counter') return el._sc || (el._sc = makeEl('span'));
      if (sel === '.ils-spoke-flow') return el._sf || (el._sf = makeEl('line'));
      if (sel === '.ils-handoff-svg-arc') return el._hsa || (el._hsa = makeEl('path'));
      if (sel === '.ils-cursor') return el._cur || (el._cur = makeEl('div'));
      if (sel === '.ils-spotlight') return el._sp || (el._sp = makeEl('div'));
      if (sel === '.ils-spotlight-agent') return el._spa || (el._spa = makeEl('span'));
      if (sel === '.ils-spotlight-dur') return el._spd || (el._spd = makeEl('span'));
      if (sel === '.ils-spotlight-metrics') return el._spm || (el._spm = makeEl('div'));
      if (sel === '.ils-spotlight-title') return el._spt || (el._spt = makeEl('div'));
      if (sel === '.ils-activity-feed') return el._af || (el._af = makeEl('div'));
      return makeEl('div');
    }},
    querySelectorAll(sel) {{
      if (sel === '.ils-node') {{
        const roles = ['supervisor', 'scout', 'retrieval', 'reader', 'summarizer', 'fact_checker', 'writer'];
        return roles.map(r => {{ const n = makeEl('button'); n.dataset.role = r; return n; }});
      }}
      return [];
    }},
    set innerHTML(v) {{ el._html = String(v); }},
    get innerHTML() {{ return el._html; }},
    set textContent(v) {{ el._text = String(v); }},
    get textContent() {{ return el._text; }},
  }};
  return el;
}}
global.document = {{ createElement: makeEl }};

const run = {{
  id: 'run_multi_pdf_p1',
  status: 'completed',
  question: 'Compare Paper A and Paper B page 1',
  reasoning_trace: [
    {{
      agent: 'writer',
      action: 'citation_audit',
      citation_audit: {{
        references: [
          {{ ref_id: 1, page: 1, evidence_id: 'ev_a1', document_id: 'doc_a', doc_name: 'Paper A' }},
          {{ ref_id: 2, page: 1, evidence_id: 'ev_b1', document_id: 'doc_b', doc_name: 'Paper B' }}
        ]
      }}
    }}
  ],
  evidence_spans: [
    {{ id: 'ev_a1', page_no: 1, document_id: 'doc_a', doc_name: 'Paper A', quote: 'Alpha result is 91.2%.' }},
    {{ id: 'ev_b1', page_no: 1, document_id: 'doc_b', doc_name: 'Paper B', quote: 'Beta result is 84.5%.' }}
  ]
}};
const meta = {{ documents: [{{ id: 'doc_a', title: 'Paper A' }}, {{ id: 'doc_b', title: 'Paper B' }}] }};
const sb = mod.compileRunToStoryboard(run, meta);

const host = makeEl('div');
const stage = mod.createInlineLiveMotionStage(host, {{}});
stage.loadCompletedRun(run, meta);
const chipsHtml = host._stage._chips.innerHTML;

console.log(JSON.stringify({{
  pool: sb.evidencePool.map(e => ({{ docId: e.docId, page: e.page, quote: e.quote }})),
  chipsHtml,
}}));
""")
    pool = data["pool"]
    assert len(pool) == 2
    by_doc = {p["docId"]: p["quote"] for p in pool}
    assert "Alpha result" in by_doc["doc_a"]
    assert "Beta result" in by_doc["doc_b"]
    chips_html = data["chipsHtml"]
    assert chips_html.count("ils-ev-chip") == 2, f"Expected 2 distinct chips for 2 PDFs on page 1: {chips_html}"
    assert "Paper A" in chips_html and "Paper B" in chips_html


# ---------------------------------------------------------------------------
# 3. Multi-PDF Theatre switches to PDF B BEFORE highlighting (never onto A)
# ---------------------------------------------------------------------------
def test_03_multi_pdf_theatre_switches_doc_and_resolve_targets_dedups_by_doc():
    app_src = APP_JS.read_text(encoding="utf-8")
    assert "const dedupDoc = itemDocKey || normDocKey({ docId, docName })" in app_src
    assert "const key = `${dedupDoc}:${page}:${quote.slice(0, 64)}:${isFigure ? \"fig\" : \"txt\"}`;" in app_src

    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    parentNode: null,
    clientWidth: 480,
    clientHeight: 640,
    offsetTop: 0,
    offsetHeight: 600,
    scrollTop: 0,
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    addEventListener() {{}},
    appendChild(child) {{ child.parentNode = el; el.children.push(child); return child; }},
    append(...kids) {{ kids.forEach(k => el.appendChild(k)); }},
    getContext() {{ return {{ save() {{}}, restore() {{}}, clearRect() {{}}, scale() {{}}, setTransform() {{}} }}; }},
    remove() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
    set innerHTML(v) {{ el._html = String(v); el.children = []; }},
    get innerHTML() {{ return el._html || ''; }},
  }};
  return el;
}}

const pdfStack = makeEl('div');
const domById = {{
  agentTheatreView: makeEl('section'),
  theatrePdfStack: pdfStack,
  theatrePdfScroll: makeEl('div'),
  theatrePdfDocName: makeEl('span'),
  theatrePdfPageInd: makeEl('span'),
}};
global.document = {{
  getElementById: (id) => domById[id] || null,
  createElement: makeEl,
  createDocumentFragment: () => makeEl('frag'),
  querySelectorAll: () => [],
}};
global.performance = {{ now: () => Date.now() }};
global.window = {{ devicePixelRatio: 1 }};
global.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 1);
global.cancelAnimationFrame = (id) => clearTimeout(id);

function makeFakePdf(docId) {{
  return {{
    _docId: docId,
    numPages: 3,
    async getPage() {{
      return {{
        getViewport: ({{ scale }}) => ({{ width: 480 * scale, height: 640 * scale, scale }}),
        render: () => ({{ promise: Promise.resolve() }}),
        getTextContent: async () => ({{ items: [] }}),
      }};
    }}
  }};
}}

const loadCalls = [];
const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async (_run, _meta, preferredDocId) => {{
    loadCalls.push(preferredDocId || 'default');
    if (preferredDocId === 'doc_missing') return null;
    const id = preferredDocId || 'doc_a';
    return {{ pdfDoc: makeFakePdf(id), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' }};
  }},
  computeExactHighlightRects: () => ({{
    ribbons: [{{ left: 20, top: 40, width: 120, height: 14 }}],
    figureRect: null,
    clusterBounds: {{ left: 20, top: 40, width: 120, height: 14 }},
  }}),
}});

(async () => {{
  const run = {{ id: 'r_multi', status: 'completed', document_ids: ['doc_a', 'doc_b'], reasoning_trace: [] }};
  theatre.setVisible(true);
  theatre.openRun(run, {{ documents: [{{ id: 'doc_a', title: 'Paper A' }}, {{ id: 'doc_b', title: 'Paper B' }}] }});
  await new Promise(r => setTimeout(r, 40));
  const beforeDoc = theatre.getDebugState().mountedDocId;

  // Target belongs to doc_b with waitForScroll: false -> MUST still switch to doc_b!
  const recB = await theatre.extractAndSweepTarget({{
    agentKey: 'writer',
    target: {{ page: 1, docId: 'doc_b', quote: 'Beta result' }},
    waitForScroll: false,
    instant: true,
    clusterKey: 'c_b',
  }});
  const afterDocB = theatre.getDebugState().mountedDocId;

  // Target belongs to doc_missing -> MUST return null and NEVER highlight onto doc_b!
  const recMissing = await theatre.extractAndSweepTarget({{
    agentKey: 'writer',
    target: {{ page: 1, docId: 'doc_missing', quote: 'Ghost result' }},
    waitForScroll: false,
    instant: true,
    clusterKey: 'c_missing',
  }});

  console.log(JSON.stringify({{
    loadCalls,
    beforeDoc,
    afterDocB,
    paintedDocB: Boolean(recB && recB.docId === 'doc_b'),
    blockedMissing: recMissing === null,
  }}));
}})();
""")
    assert data["beforeDoc"] == "doc_a"
    assert data["afterDocB"] == "doc_b"
    assert data["paintedDocB"] is True
    assert data["blockedMissing"] is True
    assert "doc_b" in data["loadCalls"]


# ---------------------------------------------------------------------------
# 4 & 5. P2P accepted/executed draws P2P arc; rejected/offered does NOT,
#        and never taints later non-P2P Supervisor handoffs!
# ---------------------------------------------------------------------------
def test_04_and_05_p2p_arc_accuracy_and_no_contamination():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

const sbAccepted = mod.compileRunToStoryboard({{
  id: 'run_p2p_ok',
  status: 'completed',
  reasoning_trace: [
    {{ agent: 'reader', action: 'peer_offer_sent', sender: 'reader', recipient: 'retrieval', detail: 'Need missing page 7' }},
    {{ agent: 'retrieval', action: 'peer_offer_accepted', sender: 'reader', recipient: 'retrieval', detail: 'Accepted page 7 fetch' }},
    {{ agent: 'retrieval', action: 'peer_handoff_executed', sender: 'reader', recipient: 'retrieval', detail: 'Delivered page 7' }},
    {{ agent: 'fact_checker', action: 'agent_handoff', sender: 'fact_checker', recipient: 'summarizer', message: 'revise_rejected_claims' }}
  ]
}});

const sbRejected = mod.compileRunToStoryboard({{
  id: 'run_p2p_rej',
  status: 'completed',
  reasoning_trace: [
    {{ agent: 'reader', action: 'peer_offer_sent', sender: 'reader', recipient: 'retrieval', detail: 'Offer page 9' }},
    {{ agent: 'retrieval', action: 'peer_offer_rejected', sender: 'reader', recipient: 'retrieval', detail: 'Budget exceeded' }},
    {{ agent: 'fact_checker', action: 'agent_handoff', sender: 'fact_checker', recipient: 'summarizer', message: 'revise_rejected_claims' }}
  ]
}});

console.log(JSON.stringify({{
  accSteps: sbAccepted.steps.map(s => ({{ action: s.action, isP2P: s.isP2P, from: s.handoffFromRole, to: s.handoffToRole, draw: s.handoff?.shouldDrawArc || false }})),
  rejSteps: sbRejected.steps.map(s => ({{ action: s.action, isP2P: s.isP2P, from: s.handoffFromRole, to: s.handoffToRole, draw: s.handoff?.shouldDrawArc || false }})),
}}));
""")
    # Accepted + Executed P2P: draws arc cleanly, and deduplicates paired accept+execute
    p2p_executed = [s for s in data["accSteps"] if s["isP2P"] and s["draw"]]
    assert len(p2p_executed) == 1, f"Expected exactly 1 deduplicated executed P2P arc: {data['accSteps']}"
    assert p2p_executed[0]["from"] == "reader"
    assert p2p_executed[0]["to"] == "retrieval"

    # Follow-up non-P2P Supervisor handoff in the SAME run MUST NOT have isP2P=True!
    non_p2p_handoff = [s for s in data["accSteps"] if s["action"] == "agent_handoff"]
    assert len(non_p2p_handoff) == 1
    assert non_p2p_handoff[0]["isP2P"] is False

    # Rejected / Offered P2P: MUST NEVER draw arc or set from/to!
    rej_p2p = [s for s in data["rejSteps"] if str(s["action"]).startswith("peer_")]
    assert len(rej_p2p) >= 1
    for s in rej_p2p:
        assert s["isP2P"] is False, f"Rejected/offered P2P must not mark isP2P=True: {s}"
        assert s["from"] is None and s["to"] is None
        assert s["draw"] is False
    # And subsequent non-P2P handoff in rejected run stays non-P2P
    rej_non_p2p = [s for s in data["rejSteps"] if s["action"] == "agent_handoff"]
    assert len(rej_non_p2p) == 1 and rej_non_p2p[0]["isP2P"] is False


# ---------------------------------------------------------------------------
# 6 & 7. Writer NEVER fake auto-verifies after 420ms; Fact-Checker verifies
#        truthfully by ID & isRunVerificationPositive handles 0/0 & INSUFFICIENT
# ---------------------------------------------------------------------------
def test_06_and_07_truthful_verification_and_no_writer_auto_verify():
    motion_src = Path(MOTION_JS).read_text(encoding="utf-8")
    # Ensure the old 420ms auto-verify hack in launchWriterTypewriter is completely gone
    assert "Math.round(420 / Math.max(0.5, state.speed))" not in motion_src

    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

const vZeroZero = mod.isRunVerificationPositive({{ supportCount: 0, rejectCount: 0, verificationStatus: 'COMPLETED' }});
const vInsuff = mod.isRunVerificationPositive({{ supportCount: 2, rejectCount: 0, verificationStatus: 'INSUFFICIENT_EVIDENCE' }});
const vRejected = mod.isRunVerificationPositive({{ supportCount: 1, rejectCount: 1, verificationStatus: 'PARTIAL' }});
const vPositive = mod.isRunVerificationPositive({{ supportCount: 3, rejectCount: 0, verificationStatus: 'VERIFIED' }});

// Test 4-state evidence labeling from Fact-Checker verified_claims / rejected_claims
const sb = mod.compileRunToStoryboard({{
  id: 'run_4state',
  status: 'completed',
  verified_claims: [{{ id: 'c1', evidence_ids: ['ev_ok'] }}],
  rejected_claims: [{{ id: 'c2', evidence_ids: ['ev_bad'] }}],
  reasoning_trace: [
    {{
      agent: 'writer',
      action: 'citation_audit',
      citation_audit: {{
        references: [
          {{ ref_id: 1, page: 1, evidence_id: 'ev_ok', document_id: 'doc_1' }},
          {{ ref_id: 2, page: 2, evidence_id: 'ev_cited', document_id: 'doc_1' }},
          {{ ref_id: 3, page: 3, evidence_id: 'ev_bad', document_id: 'doc_1' }}
        ]
      }}
    }}
  ],
  evidence_spans: [
    {{ id: 'ev_ok', page_no: 1, document_id: 'doc_1', quote: 'Supported statement.' }},
    {{ id: 'ev_cited', page_no: 2, document_id: 'doc_1', quote: 'Cited but unverified statement.' }},
    {{ id: 'ev_bad', page_no: 3, document_id: 'doc_1', quote: 'Rejected contradicted statement.' }},
    {{ id: 'ev_raw', page_no: 4, document_id: 'doc_1', quote: 'Retrieved only statement.' }}
  ]
}});

const states = Object.fromEntries(sb.evidencePool.map(e => [e.evidenceId, e.verificationState]));
console.log(JSON.stringify({{ vZeroZero, vInsuff, vRejected, vPositive, states }}));
""")
    assert data["vZeroZero"] is False
    assert data["vInsuff"] is False
    assert data["vRejected"] is False
    assert data["vPositive"] is True
    assert data["states"]["ev_ok"] == "verified"
    assert data["states"]["ev_cited"] == "cited"
    assert data["states"]["ev_bad"] == "rejected"
    assert data["states"]["ev_raw"] == "retrieved"


# ---------------------------------------------------------------------------
# 8. Backend live_progress truthfulness: initial start, queued vs predicted,
#    and failed/cancelled sync
# ---------------------------------------------------------------------------
def test_08_backend_live_progress_initial_predicted_and_finalize(monkeypatch):
    # 8a. Initial live_progress starts cleanly at Supervisor with NO fake scout or page 1
    init_lp = _build_initial_live_progress("run_init", "Check initial", [{"id": "doc_1", "name": "Paper.pdf"}])
    assert init_lp["status"] == "processing"
    assert init_lp["active_roles"] == ["supervisor"]
    assert init_lp["next_active_roles"] == []
    assert init_lp["pages"] == []
    assert init_lp["targets"] == []
    assert init_lp["activity_source"] == "actual"

    # 8b. _infer_next_active_dispatch distinguishes queued vs predicted vs completed
    roles_q, _tasks_q, src_q = _infer_next_active_dispatch(
        "supervisor",
        {"pending_tasks": [{"agent_role": "reader", "task_id": "t1"}]},
        {},
        [],
    )
    assert roles_q == ["reader"] and src_q == "queued"

    roles_p, _tasks_p, src_p = _infer_next_active_dispatch("retrieval", {}, {}, [])
    assert roles_p == ["reader"] and src_p == "predicted"

    roles_c, _tasks_c, src_c = _infer_next_active_dispatch("writer", {}, {}, [])
    assert roles_c == [] and src_c == "completed"

    # 8c. _extract_step_handoff distinguishes executed P2P vs rejected P2P
    h_exec = _extract_step_handoff([
        {"action": "peer_handoff_executed", "sender": "reader", "recipient": "retrieval", "detail": "ok"}
    ])
    assert h_exec is not None and h_exec["is_p2p"] is True and h_exec["executed"] is True and h_exec["should_draw_arc"] is True

    h_rej = _extract_step_handoff([
        {"action": "peer_offer_rejected", "sender": "reader", "recipient": "retrieval", "detail": "no"}
    ])
    assert h_rej is not None and h_rej["executed"] is False and h_rej["should_draw_arc"] is False

    # 8d. ResearchRunService._finalize_live_progress syncs live_progress on failed & cancelled
    service = ResearchRunService()
    run_id = "run_finalize_test"
    service._record_live_progress(run_id, _build_initial_live_progress(run_id, "Fail test", []))

    service._finalize_live_progress(run_id, status="failed", error="Provider timeout", active_roles=[])
    lp_failed = service.get_live_progress(run_id)
    assert lp_failed is not None
    assert lp_failed["status"] == "failed"
    assert lp_failed["active_roles"] == []
    assert lp_failed["next_active_roles"] == []
    assert lp_failed["error"] == "Provider timeout"

    # Test cancel() also finalizes live_progress cleanly
    run_id_cancel = "run_cancel_test"
    service._record_live_progress(run_id_cancel, _build_initial_live_progress(run_id_cancel, "Cancel test", []))
    monkeypatch.setattr(db, "cancel_run", lambda rid: "cancelled" if rid == run_id_cancel else None)
    status = asyncio.run(service.cancel(run_id_cancel))
    assert status == "cancelled"
    lp_cancelled = service.get_live_progress(run_id_cancel)
    assert lp_cancelled is not None
    assert lp_cancelled["status"] == "cancelled"
    assert lp_cancelled["active_roles"] == []
    assert lp_cancelled["next_active_roles"] == []


# ---------------------------------------------------------------------------
# 9. Lazy-load Theatre: 0 loadPdfForRun calls while hidden; mounts on visible
# ---------------------------------------------------------------------------
def test_09_theatre_lazy_loads_only_when_visible():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute() {{}},
    addEventListener() {{}},
    appendChild(c) {{ el.children.push(c); return c; }},
    append(...k) {{ k.forEach(c => el.children.push(c)); }},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
  return el;
}}

const domById = {{
  agentTheatreView: makeEl('section'),
  theatrePdfStack: makeEl('div'),
  theatrePdfScroll: makeEl('div'),
  theatreWaitingBanner: makeEl('div'),
}};
global.document = {{
  getElementById: (id) => domById[id] || null,
  createElement: makeEl,
  createDocumentFragment: () => makeEl('frag'),
  querySelectorAll: () => [],
}};
global.performance = {{ now: () => Date.now() }};
global.window = {{ devicePixelRatio: 1 }};
global.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 1);
global.cancelAnimationFrame = (id) => clearTimeout(id);

let pdfLoadCount = 0;
const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async () => {{
    pdfLoadCount += 1;
    return {{
      docId: 'doc_1',
      docName: 'Paper.pdf',
      pdfDoc: {{
        numPages: 2,
        getPage: async () => ({{
          getViewport: ({{ scale }}) => ({{ width: 400 * scale, height: 600 * scale, scale }}),
          render: () => ({{ promise: Promise.resolve() }}),
          getTextContent: async () => ({{ items: [] }}),
        }}),
      }},
    }};
  }},
}});

(async () => {{
  const liveRun = {{
    id: 'run_lazy_1',
    status: 'processing',
    question: 'Lazy load test',
    live_progress: {{
      status: 'processing',
      events: [{{ step: 1, node: 'retrieval', role: 'retrieval', pages: [1], targets: [] }}],
      next_active_roles: ['reader'],
      next_activity_source: 'queued',
      pages: [1],
    }},
  }};

  // Theatre is hidden (isVisible === false) -> MUST NOT call loadPdfForRun!
  theatre.onLiveRunStart(liveRun, {{}});
  await theatre.onLiveRunUpdate(liveRun, {{}});
  await new Promise(r => setTimeout(r, 25));
  const loadsWhileHidden = pdfLoadCount;

  // User switches to Theatre tab -> NOW loads PDF lazily!
  theatre.setVisible(true);
  await new Promise(r => setTimeout(r, 40));
  const loadsAfterVisible = pdfLoadCount;

  // Switching away pauses cleanly without error
  theatre.setVisible(false);

  console.log(JSON.stringify({{ loadsWhileHidden, loadsAfterVisible }}));
}})();
""")
    assert data["loadsWhileHidden"] == 0, f"Theatre eagerly loaded PDF while hidden: {data}"
    assert data["loadsAfterVisible"] == 1, f"Theatre failed to lazy-load PDF when opened: {data}"


# ---------------------------------------------------------------------------
# 10. prefers-reduced-motion + 6 separate specialist agents (including Scout)
#     + 4-panel UI controls in index.html
# ---------------------------------------------------------------------------
def test_10_reduced_motion_six_separate_agents_and_ui_hooks():
    css = MOTION_CSS.read_text(encoding="utf-8")
    assert "@media (prefers-reduced-motion: reduce)" in css
    reduced_section = css.split("@media (prefers-reduced-motion: reduce)", 1)[1]
    assert "animation: none !important;" in reduced_section
    assert ".ils-node.is-pulsing .ils-node-ring" in reduced_section
    assert ".pdf-live-scanbeam" in reduced_section
    assert ".ils-handoff-svg-arc.is-visible" in reduced_section

    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="amsKpiStrip"' in html
    assert 'id="theatrePdfDocSelect"' in html
    assert 'id="theatreCiteFilterBar"' in html

    # Verify InlineLiveMotionStage renders Scout as a separate 7th node (NOT collapsed into retrieval!)
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});
let capturedHtml = '';
const host = {{
  set innerHTML(v) {{ capturedHtml = String(v); }},
  get innerHTML() {{ return capturedHtml; }},
  closest() {{ return null; }},
  querySelector() {{
    return {{
      dataset: {{}},
      style: {{ setProperty() {{}} }},
      classList: {{ add() {{}}, remove() {{}}, toggle() {{}} }},
      setAttribute() {{}},
      addEventListener() {{}},
      querySelector() {{
        return {{
          dataset: {{}},
          style: {{ setProperty() {{}} }},
          classList: {{ add() {{}}, remove() {{}}, toggle() {{}} }},
          setAttribute() {{}},
          addEventListener() {{}},
          querySelectorAll: () => [],
        }};
      }},
      querySelectorAll() {{ return []; }},
    }};
  }},
}};
global.document = {{ createElement: () => ({{}}) }};
mod.createInlineLiveMotionStage(host, {{}});
const roles = Array.from(capturedHtml.matchAll(/data-role="([^"]+)"/g)).map(m => m[1]);
console.log(JSON.stringify({{ roles }}));
""")
    assert data["roles"] == [
        "supervisor",
        "scout",
        "retrieval",
        "reader",
        "summarizer",
        "fact_checker",
        "writer",
    ], f"Expected Hub + 6 separate specialist agents including scout, got: {data['roles']}"


# ---------------------------------------------------------------------------
# 11. PR 0 Contract, TaskScheduler/AgentTaskExecutor real-time lifecycle,
#     per-claim mixed verdicts, out-of-order/dedup normalizer, & renderContext
# ---------------------------------------------------------------------------
def test_11_pr0_lifecycle_per_claim_verdicts_and_theatre_render_context():
    # 11a. Real-time parallel task_created -> task_started -> task_completed via AgentTaskExecutor
    service = ResearchRunService()
    run_id = "run_pr0_parallel"
    service._record_live_progress(run_id, _build_initial_live_progress(run_id, "Parallel lifecycle", []))
    captured_live: list[dict] = []

    def _runner_retrieval(task_state):
        import time as _t
        _t.sleep(0.03)
        return {"retrieved_docs": [{"page_no": 2, "doc_id": "doc_a", "text": "Evidence A"}]}

    def _runner_reader(task_state):
        import time as _t
        _t.sleep(0.03)
        return {"source_units": [{"id": "su_b", "page_no": 4, "doc_id": "doc_b", "text": "Evidence B"}]}

    executor = AgentTaskExecutor(
        {"retrieval": _runner_retrieval, "reader": _runner_reader},
        max_concurrency=2,
    )
    tasks = [
        AgentTask(task_id="t_ret_1", role="retrieval", objective="Search A", run_id=run_id, parent_task_id="t_root", metadata={"target_doc_id": "doc_a.pdf"}),
        AgentTask(task_id="t_read_2", role="reader", objective="Read B", run_id=run_id, parent_task_id="t_root", metadata={"target_doc_id": "doc_b.pdf"}),
    ]

    with bind_motion_event_emitter(run_id, lambda ev: (captured_live.append(ev), service._on_live_motion_event(run_id, ev))):
        batch = executor.execute_tasks(tasks, {"run_id": run_id, "query": "Compare A & B"})

    event_types_by_task: dict[str, list[str]] = {}
    for ev in captured_live:
        tid = ev.get("task_id")
        if tid:
            event_types_by_task.setdefault(tid, []).append(ev["event_type"])
    assert event_types_by_task["t_ret_1"] == ["task_created", "task_started", "task_completed"]
    assert event_types_by_task["t_read_2"] == ["task_created", "task_started", "task_completed"]
    assert all(ev["parent_task_id"] == "t_root" for ev in captured_live if ev.get("task_id"))
    completed_evs = [ev for ev in captured_live if ev["event_type"] == "task_completed"]
    assert all(ev["started_at"] and ev["finished_at"] and ev["duration_ms"] is not None for ev in completed_evs)
    assert len(batch.lifecycle_events) == 6
    lp = service.get_live_progress(run_id)
    assert lp is not None and len(lp.get("motion_events") or []) >= 6

    # 11b. Per-claim mixed verdicts (E1 -> SUPPORT, E2 -> CONTRADICT on same Claim C1)
    claim_vers = build_claim_verifications(
        verified_claims=[
            {
                "claim_id": "claim_01",
                "claim_text": "Model X reaches 92% accuracy.",
                "evidence_results": [
                    {"evidence_id": "ev_01", "verdict": "SUPPORT", "rationale": "Matches Table 2"},
                    {"evidence_id": "ev_02", "verdict": "CONTRADICT", "rationale": "Appendix reports 81%"},
                ],
            }
        ]
    )
    verdict_map = resolve_evidence_verdict_map(claim_vers)
    assert verdict_map["ev_01"]["verification_state"] == "verified"
    assert verdict_map["ev_01"]["rationale"] == "Matches Table 2"
    assert verdict_map["ev_02"]["verification_state"] == "rejected"
    assert verdict_map["ev_02"]["rationale"] == "Appendix reports 81%"

    # 11c. Frontend MotionEventNormalizer: out-of-order sorting, duplicate event_id dedup,
    #      and Theatre ingestLiveEvents + renderContext late-PDF rejection
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

// Out-of-order + duplicate event_id normalization
const norm = mod.normalizeMotionEvents({{
  id: 'run_norm',
  status: 'processing',
  motion_events: [
    {{ event_id: 'evt_3', sequence: 3, task_id: 't2', parent_task_id: 't1', role: 'reader', event_type: 'task_completed', status: 'completed', started_at: '2026-12-06T10:00:01Z', finished_at: '2026-12-06T10:00:02Z', duration_ms: 1000 }},
    {{ event_id: 'evt_1', sequence: 1, task_id: 't1', parent_task_id: null, role: 'retrieval', event_type: 'task_started', status: 'running', started_at: '2026-12-06T10:00:00Z' }},
    {{ event_id: 'evt_2', sequence: 2, task_id: 't2', parent_task_id: 't1', role: 'reader', event_type: 'task_started', status: 'running', started_at: '2026-12-06T10:00:01Z' }},
    {{ event_id: 'evt_2', sequence: 2, task_id: 't2', parent_task_id: 't1', role: 'reader', event_type: 'task_started', status: 'running', started_at: '2026-12-06T10:00:01Z' }}
  ]
}});

// Theatre renderContext stale async PDF switch test + headless ingestLiveEvents accumulation
function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    parentNode: null,
    clientWidth: 480,
    clientHeight: 640,
    offsetTop: 0,
    offsetHeight: 600,
    scrollTop: 0,
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute() {{}},
    addEventListener() {{}},
    appendChild(child) {{ child.parentNode = el; el.children.push(child); return child; }},
    append(...kids) {{ kids.forEach(k => el.appendChild(k)); }},
    getContext() {{ return {{ save() {{}}, restore() {{}}, clearRect() {{}}, scale() {{}}, setTransform() {{}} }}; }},
    remove() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
  return el;
}}
const domById = {{
  agentTheatreView: makeEl('section'),
  theatrePdfStack: makeEl('div'),
  theatrePdfScroll: makeEl('div'),
  theatrePdfDocName: makeEl('span'),
}};
global.document = {{
  getElementById: (id) => domById[id] || null,
  createElement: makeEl,
  createDocumentFragment: () => makeEl('frag'),
  querySelectorAll: () => [],
}};
global.performance = {{ now: () => Date.now() }};
global.window = {{ devicePixelRatio: 1 }};
global.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 1);
global.cancelAnimationFrame = (id) => clearTimeout(id);

function makeFakePdf(docId) {{
  return {{
    _docId: docId,
    numPages: 3,
    async getPage() {{
      return {{
        getViewport: ({{ scale }}) => ({{ width: 480 * scale, height: 640 * scale, scale }}),
        render: () => ({{ promise: Promise.resolve() }}),
        getTextContent: async () => ({{ items: [] }}),
      }};
    }},
  }};
}}

let resolveSlowA = null;
const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async (_run, _meta, preferredDocId) => {{
    if (preferredDocId === 'doc_slow_a') {{
      return await new Promise(r => {{ resolveSlowA = () => r({{ pdfDoc: makeFakePdf('doc_slow_a'), docId: 'doc_slow_a', docName: 'Slow A' }}); }});
    }}
    const id = preferredDocId || 'doc_init';
    return {{ pdfDoc: makeFakePdf(id), docId: id, docName: id }};
  }},
  computeExactHighlightRects: () => ({{
    ribbons: [{{ left: 10, top: 20, width: 100, height: 14 }}],
    figureRect: null,
    clusterBounds: {{ left: 10, top: 20, width: 100, height: 14 }},
  }}),
}});

(async () => {{
  // Hidden ingestion across 2 polls keeps BOTH events even if poll 2 drops event 1
  theatre.onLiveRunStart({{ id: 'r_buf', status: 'processing' }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'r_buf', status: 'processing', live_progress: {{ events: [{{ event_id: 'e1', sequence: 1, role: 'retrieval' }}] }} }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'r_buf', status: 'processing', live_progress: {{ events: [{{ event_id: 'e2', sequence: 2, role: 'reader' }}] }} }}, {{}});
  const ingestedWhileHidden = theatre.getDebugState().ingestedEventCount;

  // Now test rapid PDF switch: doc_slow_a starts, doc_fast_b finishes first, then doc_slow_a resolves LATE -> MUST be rejected!
  theatre.setVisible(true);
  theatre.openRun({{ id: 'r_race', status: 'completed', document_ids: ['doc_init', 'doc_slow_a', 'doc_fast_b'] }}, {{}});
  await new Promise(r => setTimeout(r, 30));

  const pSlowA = theatre.extractAndSweepTarget({{
    agentKey: 'writer',
    target: {{ page: 1, docId: 'doc_slow_a', quote: 'Slow A quote' }},
    instant: true,
    clusterKey: 'c_slow_a',
  }});
  await new Promise(r => setTimeout(r, 10));
  const recFastB = await theatre.extractAndSweepTarget({{
    agentKey: 'writer',
    target: {{ page: 2, docId: 'doc_fast_b', quote: 'Fast B quote' }},
    instant: true,
    clusterKey: 'c_fast_b',
  }});
  if (resolveSlowA) resolveSlowA();
  const recSlowA = await pSlowA;
  const finalMountedDoc = theatre.getDebugState().mountedDocId;

  console.log(JSON.stringify({{
    normSeqs: norm.map(e => e.sequence),
    normIds: norm.map(e => e.event_id),
    normParent: norm[1]?.parent_task_id || null,
    normDurMs: norm[2]?.duration_ms ?? null,
    ingestedWhileHidden,
    recFastBDoc: recFastB?.docId || null,
    recSlowARejected: recSlowA === null,
    finalMountedDoc,
  }}));
}})();
""")
    assert data["normSeqs"] == [1, 2, 3]
    assert data["normIds"] == ["evt_1", "evt_2", "evt_3"]
    assert data["normParent"] == "t1"
    assert data["normDurMs"] == 1000
    assert data["ingestedWhileHidden"] == 2
    assert data["recFastBDoc"] == "doc_fast_b"
    assert data["recSlowARejected"] is True
    assert data["finalMountedDoc"] == "doc_fast_b"


# ---------------------------------------------------------------------------
# 12. Monotonic sequence across emitter exit + concurrent scheduler/node append
# ---------------------------------------------------------------------------
def test_12_monotonic_sequence_and_concurrent_scheduler_node_append():
    service = ResearchRunService()
    run_id = "run_pr1_seq_concurrent"
    service._record_live_progress(run_id, _build_initial_live_progress(run_id, "Concurrent order", []))

    start_barrier = threading.Barrier(2)
    errors: list[BaseException] = []
    node_snap_holder: list[dict] = []

    def _scheduler_worker():
        try:
            with bind_motion_event_emitter(run_id, lambda ev: service._on_live_motion_event(run_id, ev)):
                start_barrier.wait(timeout=3)
                for i in range(4):
                    ev = build_motion_event(
                        run_id=run_id,
                        task_id=f"t_sched_{i}",
                        role="retrieval",
                        event_type="task_started",
                        status="running",
                        attempt=1,
                    )
                    emit_motion_event(ev, run_id=run_id)
                    # Re-sending identical event_id must be deduped without consuming a sequence number
                    emit_motion_event(ev, run_id=run_id)
                for i in range(4):
                    emit_motion_event(
                        build_motion_event(
                            run_id=run_id,
                            task_id=f"t_sched_{i}",
                            role="retrieval",
                            event_type="task_completed",
                            status="completed",
                            attempt=1,
                        ),
                        run_id=run_id,
                    )
        except BaseException as exc:
            errors.append(exc)

    def _node_worker():
        try:
            start_barrier.wait(timeout=3)
            time.sleep(0.002)
            live_snap = _build_live_step_snapshot(
                "retrieval_node",
                {"retrieved_docs": [{"page_no": 3, "doc_id": "doc_a", "text": "Concurrent evidence"}]},
                {"run_id": run_id, "retrieved_docs": [{"page_no": 3, "doc_id": "doc_a", "text": "Concurrent evidence"}]},
                [{"id": "doc_a", "name": "Paper.pdf"}],
                step=1,
                elapsed=0.25,
                run_id=run_id,
            )
            committed = service._record_node_step_progress(
                run_id, live_snap, "Concurrent order", [{"id": "doc_a", "name": "Paper.pdf"}]
            )
            assert committed is not None
            live_snap["event_id"] = committed["event_id"]
            live_snap["sequence"] = committed["sequence"]
            node_snap_holder.append(_compact_snapshot_for_trace(live_snap))
        except BaseException as exc:
            errors.append(exc)

    t_sched = threading.Thread(target=_scheduler_worker)
    t_node = threading.Thread(target=_node_worker)
    t_sched.start()
    t_node.start()
    t_sched.join(timeout=5)
    t_node.join(timeout=5)
    assert not errors, f"Concurrent worker raised: {errors}"

    # Finalize AFTER exiting bind_motion_event_emitter -> sequence MUST continue monotonically (NOT reset to 1!)
    service._finalize_live_progress(run_id, "completed", active_roles=[])

    lp = service.get_live_progress(run_id)
    assert lp is not None
    m_events = lp["motion_events"]
    seqs = [e["sequence"] for e in m_events]
    # 1 initial run_started + 8 scheduler events + 1 node step + 1 run_completed = 11 unique events
    assert len(m_events) == 11, f"Lost or duplicated concurrent events: {[(e.get('event_type'), e.get('sequence')) for e in m_events]}"
    assert seqs == list(range(1, 12)), f"Non-monotonic sequence across emitter exit: {seqs}"
    assert m_events[0]["event_type"] == "run_started" and m_events[0]["task_id"] is None
    assert m_events[-1]["event_type"] == "run_completed"
    assert m_events[-1]["role"] == "writer"
    assert lp["active_roles"] == []
    assert lp["running_tasks"] == []
    assert lp["is_finalized"] is True
    assert lp["terminal_event_id"] == m_events[-1]["event_id"]

    # Shared (event_id, sequence) across motion_events, events, and live_pdf_snapshot while preserving graph step
    assert len(node_snap_holder) == 1
    compacted_snap = node_snap_holder[0]
    node_motion = next(e for e in m_events if e["event_id"] == compacted_snap["event_id"])
    node_legacy = next(e for e in lp["events"] if e["event_id"] == compacted_snap["event_id"])
    assert node_motion["sequence"] == compacted_snap["sequence"]
    assert node_legacy["sequence"] == compacted_snap["sequence"]
    assert compacted_snap["step"] == 1
    assert node_legacy["step"] == 1


# ---------------------------------------------------------------------------
# 13. Idempotent single-terminal finalize, DB-confirmed error/cancel race,
#     late events ignored, & immediate no-motion run
# ---------------------------------------------------------------------------
def test_13_double_finalize_cancel_and_db_status_sync(monkeypatch, tmp_path):
    db_file = tmp_path / "pr1_finalize.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_file))
    db.init_db()

    # 13a. Double finalize (cancel + concurrent coroutine finalize) -> exactly ONE run_cancelled; late events ignored
    service = ResearchRunService()
    run_id = "run_double_cancel"
    service._record_live_progress(run_id, _build_initial_live_progress(run_id, "Double cancel", []))
    service._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, task_id="t1", role="retrieval", event_type="task_started", status="running", attempt=1),
    )

    with monkeypatch.context() as mp:
        mp.setattr(db, "cancel_run", lambda rid: "cancelled" if rid == run_id else None)
        status = asyncio.run(service.cancel(run_id))
        assert status == "cancelled"
    # Second finalize from coroutine (even attempting "failed" or "cancelled") MUST be ignored
    service._finalize_live_progress(run_id, "cancelled", active_roles=[])
    service._finalize_live_progress(run_id, "failed", error="Late race error", active_roles=["retrieval"])

    # Late event arriving after finalize MUST NOT append or re-light any agent
    service._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, task_id="t2", role="reader", event_type="task_started", status="running", attempt=1),
    )
    lp = service.get_live_progress(run_id)
    assert lp is not None
    assert lp["status"] == "cancelled"
    assert lp["is_finalized"] is True
    assert lp["active_roles"] == []
    assert lp["running_tasks"] == []
    term_evs = [e for e in lp["motion_events"] if e["event_type"].startswith("run_") and e["event_type"] != "run_started"]
    assert len(term_evs) == 1 and term_evs[0]["event_type"] == "run_cancelled"
    assert not any(e.get("task_id") == "t2" for e in lp["motion_events"])

    # 13b. Exception path when DB already flipped to 'cancelled' -> live_progress MUST finalize as 'cancelled', NOT 'failed'
    pdf_path = tmp_path / "cancel_race.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")
    db.save_document("doc_cr", "cancel_race.pdf", str(pdf_path), pdf_path.stat().st_size)

    class _CancelThenFailGraph:
        async def astream(self, state, stream_mode):
            rid = state["run_id"]
            # Simulate user cancelling in DB mid-run just before an exception occurs
            db.cancel_run(rid)
            raise RuntimeError("Worker aborted after cancel")
            yield {}

    monkeypatch.setattr(research_runs_module, "build_research_rag_graph", lambda **kwargs: _CancelThenFailGraph())

    async def _run_cancel_race():
        svc = ResearchRunService()
        req = ResearchRequest(query="Race test", config=RunConfig.capture(), mode="cpu_min", document_ids=("doc_cr",))
        started = await svc.start(req)
        res = await started.task
        lp_after = svc.get_live_progress(res.record["id"])
        return res.record, lp_after

    rec_race, lp_race = asyncio.run(_run_cancel_race())
    assert rec_race["status"] == "cancelled"
    assert lp_race is not None
    assert lp_race["status"] == "cancelled"
    assert lp_race["active_roles"] == []
    assert [e["event_type"] for e in lp_race["motion_events"] if e["event_type"].startswith("run_")] == [
        "run_started",
        "run_cancelled",
    ]

    # 13c. Immediate-terminal run with missing documents creates NO live_progress motion stream
    async def _run_immediate_missing():
        svc = ResearchRunService()
        req = ResearchRequest(query="Missing doc", config=RunConfig.capture(), mode="cpu_min", document_ids=(), auto_scout=False)
        started = await svc.start(req)
        return started.record, svc.get_live_progress(started.record["id"])

    rec_imm, lp_imm = asyncio.run(_run_immediate_missing())
    assert rec_imm["status"] == "completed"
    assert lp_imm is None


# ---------------------------------------------------------------------------
# 14. Real AgentTaskExecutor timeout->retry + parallel same-role tasks +
#     late attempt-1 timeout + attempt=0 skipped/cancelled
# ---------------------------------------------------------------------------
def test_14_parallel_same_role_retry_late_timeout_and_attempt_zero():
    # 14a. Real AgentTaskExecutor -> TaskScheduler timeout -> task_retried(attempt=2) -> completed
    svc_seq = ResearchRunService()
    run_seq = "run_exec_retry"
    svc_seq._record_live_progress(run_seq, _build_initial_live_progress(run_seq, "Retry via executor", []))
    attempts_seen: list[int] = []

    def _retry_runner(_task_state):
        attempts_seen.append(len(attempts_seen) + 1)
        if len(attempts_seen) == 1:
            ce = get_current_cancel_event()
            if ce is not None:
                ce.wait(0.25)
            else:
                time.sleep(0.25)
            raise TimeoutError("Timed out on attempt 1")
        return {"retrieved_docs": [{"page_no": 4, "doc_id": "doc_r", "text": "Recovered attempt 2"}]}

    exec_retry = AgentTaskExecutor({"retrieval": _retry_runner}, max_concurrency=1)
    retry_task = AgentTask(
        task_id="t_ret_retry",
        role="retrieval",
        objective="Retry retrieval after timeout",
        run_id=run_seq,
        parent_task_id="fc_handoff_1",
        deadline_seconds=0.05,
        metadata={"max_retries": 1, "retry_delay_seconds": 0.02, "target_doc_id": "doc_r.pdf"},
    )
    with bind_motion_event_emitter(run_seq, lambda ev: svc_seq._on_live_motion_event(run_seq, ev)):
        exec_retry.execute_tasks([retry_task], {"run_id": run_seq, "query": "Retry check"})

    lp_seq = svc_seq.get_live_progress(run_seq)
    assert lp_seq is not None
    task_evs = [e for e in lp_seq["motion_events"] if e.get("task_id") == "t_ret_retry"]
    assert [(e["event_type"], e["attempt"], e["will_retry"]) for e in task_evs] == [
        ("task_created", 0, False),
        ("task_started", 1, False),
        ("task_timed_out", 1, True),
        ("task_retried", 2, False),
        ("task_completed", 2, False),
    ]
    assert [e["sequence"] for e in lp_seq["motion_events"]] == list(range(1, len(lp_seq["motion_events"]) + 1))
    assert lp_seq["running_tasks"] == []
    assert lp_seq["retrying_tasks"] == []
    assert lp_seq["active_roles"] == []

    # 14b. Parallel same-role tasks + late attempt-1 timeout + attempt=0 skipped/cancelled
    svc_par = ResearchRunService()
    run_par = "run_par_same_role"
    svc_par._record_live_progress(run_par, _build_initial_live_progress(run_par, "Parallel same role", []))

    def _emit(ev_dict):
        svc_par._on_live_motion_event(run_par, ev_dict)

    _emit(build_motion_event(run_id=run_par, task_id="t1", role="retrieval", event_type="task_created", status="queued", attempt=0))
    _emit(build_motion_event(run_id=run_par, task_id="t2", role="retrieval", event_type="task_created", status="queued", attempt=0))
    _emit(build_motion_event(run_id=run_par, task_id="t3_skip", role="reader", event_type="task_created", status="queued", attempt=0))
    _emit(build_motion_event(run_id=run_par, task_id="t4_cancel", role="reader", event_type="task_created", status="queued", attempt=0))

    _emit(build_motion_event(run_id=run_par, task_id="t1", role="retrieval", event_type="task_started", status="running", attempt=1))
    _emit(build_motion_event(run_id=run_par, task_id="t2", role="retrieval", event_type="task_started", status="running", attempt=1))
    lp_both = svc_par.get_live_progress(run_par)
    assert {rt["task_id"] for rt in lp_both["running_tasks"]} == {"t1", "t2"}
    assert lp_both["active_roles"] == ["retrieval"]

    # t1 times out attempt 1 (will_retry=True) -> t2 still running, so retrieval stays active!
    _emit(build_motion_event(run_id=run_par, task_id="t1", role="retrieval", event_type="task_timed_out", status="retrying", attempt=1, will_retry=True))
    lp_wait = svc_par.get_live_progress(run_par)
    assert [rt["task_id"] for rt in lp_wait["running_tasks"]] == ["t2"]
    assert [wt["task_id"] for wt in lp_wait["retrying_tasks"]] == ["t1"]
    assert lp_wait["active_roles"] == ["retrieval"]

    # t1 starts attempt 2 -> then late attempt-1 timeout arrives -> MUST NOT clear attempt 2!
    _emit(build_motion_event(run_id=run_par, task_id="t1", role="retrieval", event_type="task_retried", status="retrying", attempt=2))
    _emit(build_motion_event(run_id=run_par, task_id="t1", role="retrieval", event_type="task_timed_out", status="timed_out", attempt=1, will_retry=False))
    lp_late = svc_par.get_live_progress(run_par)
    assert {(rt["task_id"], rt["attempt"]) for rt in lp_late["running_tasks"]} == {("t1", 2), ("t2", 1)}
    assert lp_late["retrying_tasks"] == []
    assert lp_late["active_roles"] == ["retrieval"]

    # t2 finishes -> retrieval STILL active because t1 attempt 2 is running
    _emit(build_motion_event(run_id=run_par, task_id="t2", role="retrieval", event_type="task_completed", status="completed", attempt=1))
    lp_one_left = svc_par.get_live_progress(run_par)
    assert [(rt["task_id"], rt["attempt"]) for rt in lp_one_left["running_tasks"]] == [("t1", 2)]
    assert lp_one_left["active_roles"] == ["retrieval"]

    # attempt=0 skip & cancel only clear queued tasks, never running t1
    _emit(build_motion_event(run_id=run_par, task_id="t3_skip", role="reader", event_type="task_skipped", status="skipped", attempt=0))
    _emit(build_motion_event(run_id=run_par, task_id="t4_cancel", role="reader", event_type="task_cancelled", status="cancelled", attempt=0))
    lp_after_a0 = svc_par.get_live_progress(run_par)
    assert lp_after_a0["queued_tasks"] == []
    assert [(rt["task_id"], rt["attempt"]) for rt in lp_after_a0["running_tasks"]] == [("t1", 2)]

    # t1 attempt 2 finishes -> NO running tasks, active_roles == []
    _emit(build_motion_event(run_id=run_par, task_id="t1", role="retrieval", event_type="task_completed", status="completed", attempt=2))
    lp_idle = svc_par.get_live_progress(run_par)
    assert lp_idle["running_tasks"] == []
    assert lp_idle["active_roles"] == []


# ---------------------------------------------------------------------------
# 15. Sequential direct-graph path preserves queued/predicted coordination
#     while running_tasks == [] and turns off all nodes on run_completed
# ---------------------------------------------------------------------------
def test_15_sequential_direct_graph_path_preserves_coordination_metadata():
    svc = ResearchRunService()
    run_id = "run_seq_direct_graph"
    svc._record_live_progress(run_id, _build_initial_live_progress(run_id, "Sequential direct graph", []))

    snap1 = _build_live_step_snapshot(
        "supervisor_hub_node",
        {"pending_tasks": [{"task_id": "seq_r1", "role": "reader", "objective": "Read section 2"}]},
        {"run_id": run_id},
        [{"id": "doc_seq", "name": "Seq.pdf"}],
        step=1,
        elapsed=0.1,
        run_id=run_id,
    )
    svc._record_node_step_progress(run_id, snap1, "Sequential direct graph", [{"id": "doc_seq", "name": "Seq.pdf"}])
    lp_step1 = svc.get_live_progress(run_id)
    assert lp_step1 is not None
    assert lp_step1["running_tasks"] == []
    assert lp_step1["next_active_roles"] == ["reader"]
    assert lp_step1["next_activity_source"] == "queued"

    snap2 = _build_live_step_snapshot(
        "reader_node",
        {"source_units": [{"id": "u1", "doc_id": "doc_seq", "page_no": 3, "text": "Exact sequential finding."}]},
        {"run_id": run_id, "source_units": [{"id": "u1", "doc_id": "doc_seq", "page_no": 3, "text": "Exact sequential finding."}]},
        [{"id": "doc_seq", "name": "Seq.pdf"}],
        step=2,
        elapsed=0.3,
        run_id=run_id,
    )
    svc._record_node_step_progress(run_id, snap2, "Sequential direct graph", [{"id": "doc_seq", "name": "Seq.pdf"}])
    lp_step2 = svc.get_live_progress(run_id)
    assert lp_step2 is not None
    assert lp_step2["running_tasks"] == []
    assert lp_step2["next_active_roles"] == ["summarizer"]
    assert lp_step2["next_activity_source"] == "predicted"

    svc._finalize_live_progress(run_id, "completed", active_roles=[])
    lp_done = svc.get_live_progress(run_id)
    assert lp_done is not None and lp_done["active_roles"] == []

    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});
function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    _html: '',
    _text: '',
    _attrs: {{}},
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f === undefined) {{ if (el._classes.has(c)) el._classes.delete(c); else el._classes.add(c); }} else if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute(k, v) {{ el._attrs[k] = String(v); }},
    getAttribute(k) {{ return el._attrs[k] || null; }},
    addEventListener() {{}},
    closest() {{ return null; }},
    querySelector(sel) {{
      if (sel === '.inline-live-stage') return el._stage || (el._stage = makeEl('div'));
      if (sel === '.ils-evidence-chips') return el._chips || (el._chips = makeEl('div'));
      if (sel === '.ils-status-badge') return el._sb || (el._sb = makeEl('span'));
      if (sel === '.ils-status-label') return el._sl || (el._sl = makeEl('span'));
      if (sel === '.ils-hub-mode') return el._hm || (el._hm = makeEl('span'));
      if (sel === '.ils-round-pill') return el._rp || (el._rp = makeEl('span'));
      if (sel === '.ils-handoff-arc') return el._ha || (el._ha = makeEl('span'));
      if (sel === '.ils-step-counter') return el._sc || (el._sc = makeEl('span'));
      if (sel === '.ils-spoke-flow') return el._sf || (el._sf = makeEl('line'));
      if (sel === '.ils-handoff-svg-arc') return el._hsa || (el._hsa = makeEl('path'));
      if (sel === '.ils-cursor') return el._cur || (el._cur = makeEl('div'));
      if (sel === '.ils-spotlight') return el._sp || (el._sp = makeEl('div'));
      if (sel === '.ils-spotlight-agent') return el._spa || (el._spa = makeEl('span'));
      if (sel === '.ils-spotlight-dur') return el._spd || (el._spd = makeEl('span'));
      if (sel === '.ils-spotlight-metrics') return el._spm || (el._spm = makeEl('div'));
      if (sel === '.ils-spotlight-title') return el._spt || (el._spt = makeEl('div'));
      if (sel === '.ils-activity-feed') return el._af || (el._af = makeEl('div'));
      return makeEl('div');
    }},
    querySelectorAll(sel) {{
      if (sel === '.ils-node') {{
        if (!el._nodes) {{
          const roles = ['supervisor', 'scout', 'retrieval', 'reader', 'summarizer', 'fact_checker', 'writer'];
          el._nodes = roles.map(r => {{ const n = makeEl('button'); n.dataset.role = r; return n; }});
        }}
        return el._nodes;
      }}
      return [];
    }},
    set innerHTML(v) {{ el._html = String(v); }},
    get innerHTML() {{ return el._html; }},
    set textContent(v) {{ el._text = String(v); }},
    get textContent() {{ return el._text; }},
  }};
  return el;
}}
global.document = {{ createElement: makeEl }};

const host = makeEl('div');
const stage = mod.createInlineLiveMotionStage(host, {{}});
const nodes = () => host._stage._nodes.map(n => ({{
  role: n.dataset.role,
  active: n.classList.contains('is-active'),
  predicted: n.classList.contains('is-predicted'),
  pulsing: n.classList.contains('is-pulsing'),
}}));

stage.onLiveRunUpdate({{ id: {json.dumps(run_id)}, status: 'processing', live_progress: {json.dumps(lp_step1)} }}, {{}});
const afterStep1 = {{ dbg: stage.getDebugState(), nodes: nodes(), title: host._stage._spt.textContent }};

stage.onLiveRunUpdate({{ id: {json.dumps(run_id)}, status: 'processing', live_progress: {json.dumps(lp_step2)} }}, {{}});
const afterStep2 = {{ dbg: stage.getDebugState(), nodes: nodes(), title: host._stage._spt.textContent }};

stage.onLiveRunUpdate({{ id: {json.dumps(run_id)}, status: 'completed', live_progress: {json.dumps(lp_done)} }}, {{}});
const afterDone = {{ dbg: stage.getDebugState(), nodes: nodes() }};

console.log(JSON.stringify({{ afterStep1, afterStep2, afterDone }}));
""")
    assert data["afterStep1"]["dbg"]["activeRoles"] == ["reader"]
    assert any(n["role"] == "reader" and n["active"] and not n["predicted"] for n in data["afterStep1"]["nodes"])

    assert data["afterStep2"]["dbg"]["activeRoles"] == ["summarizer"]
    assert any(n["role"] == "summarizer" and n["predicted"] and not n["active"] and not n["pulsing"] for n in data["afterStep2"]["nodes"])

    assert data["afterDone"]["dbg"]["activeRoles"] == []
    assert not any(n["active"] or n["predicted"] or n["pulsing"] for n in data["afterDone"]["nodes"])


# ---------------------------------------------------------------------------
# 16. Frontend unified pipeline: Theatre == Normalizer, retry rows, attempt=0,
#     no PDF jump/highlight steal on retry, & DB-vs-finalize polling race
# ---------------------------------------------------------------------------
def test_16_frontend_unified_pipeline_retry_pdf_stability_and_terminal_poll_race():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    parentNode: null,
    clientWidth: 480,
    clientHeight: 640,
    offsetTop: 0,
    offsetHeight: 600,
    scrollTop: 0,
    _html: '',
    _text: '',
    _attrs: {{}},
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f === undefined) {{ if (el._classes.has(c)) el._classes.delete(c); else el._classes.add(c); }} else if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute(k, v) {{ el._attrs[k] = String(v); }},
    getAttribute(k) {{ return el._attrs[k] || null; }},
    _listeners: {{}},
    addEventListener(type, fn) {{
      if (!el._listeners[type]) el._listeners[type] = [];
      el._listeners[type].push(fn);
    }},
    click() {{
      (el._listeners.click || []).forEach(fn => fn({{ stopPropagation() {{}} }}));
    }},
    closest() {{ return null; }},
    appendChild(child) {{ child.parentNode = el; el.children.push(child); return child; }},
    append(...kids) {{ kids.forEach(k => el.appendChild(k)); }},
    getContext() {{ return {{ save() {{}}, restore() {{}}, clearRect() {{}}, scale() {{}}, setTransform() {{}} }}; }},
    remove() {{}},
    querySelector(sel) {{
      if (sel === '.inline-live-stage') return el._stage || (el._stage = makeEl('div'));
      if (sel === '.ils-evidence-chips') return el._chips || (el._chips = makeEl('div'));
      if (sel === '.ils-status-badge') return el._sb || (el._sb = makeEl('span'));
      if (sel === '.ils-status-label') return el._sl || (el._sl = makeEl('span'));
      if (sel === '.ils-hub-mode') return el._hm || (el._hm = makeEl('span'));
      if (sel === '.ils-round-pill') return el._rp || (el._rp = makeEl('span'));
      if (sel === '.ils-handoff-arc') return el._ha || (el._ha = makeEl('span'));
      if (sel === '.ils-step-counter') return el._sc || (el._sc = makeEl('span'));
      if (sel === '.ils-spoke-flow') return el._sf || (el._sf = makeEl('line'));
      if (sel === '.ils-handoff-svg-arc') return el._hsa || (el._hsa = makeEl('path'));
      if (sel === '.ils-cursor') return el._cur || (el._cur = makeEl('div'));
      if (sel === '.ils-spotlight') return el._sp || (el._sp = makeEl('div'));
      if (sel === '.ils-spotlight-agent') return el._spa || (el._spa = makeEl('span'));
      if (sel === '.ils-spotlight-dur') return el._spd || (el._spd = makeEl('span'));
      if (sel === '.ils-spotlight-metrics') return el._spm || (el._spm = makeEl('div'));
      if (sel === '.ils-spotlight-title') return el._spt || (el._spt = makeEl('div'));
      if (sel === '.ils-activity-feed') return el._af || (el._af = makeEl('div'));
      if (sel === '[data-ils-action="toggle-log"]') return el._lt || (el._lt = makeEl('button'));
      return makeEl('div');
    }},
    querySelectorAll(sel) {{
      if (sel === '.ils-node') {{
        if (!el._nodes) {{
          const roles = ['supervisor', 'scout', 'retrieval', 'reader', 'summarizer', 'fact_checker', 'writer'];
          el._nodes = roles.map(r => {{ const n = makeEl('button'); n.dataset.role = r; return n; }});
        }}
        return el._nodes;
      }}
      return [];
    }},
    set innerHTML(v) {{ el._html = String(v); }},
    get innerHTML() {{ return el._html; }},
    set textContent(v) {{ el._text = String(v); }},
    get textContent() {{ return el._text; }},
  }};
  return el;
}}

const domById = {{
  agentTheatreView: makeEl('section'),
  theatrePdfStack: makeEl('div'),
  theatrePdfScroll: makeEl('div'),
  theatrePdfDocName: makeEl('span'),
  theatreWaitingBanner: makeEl('div'),
  theatreManuscriptKicker: makeEl('div'),
  theatreManuscriptMeta: makeEl('div'),
  theatreStageDot: makeEl('span'),
  theatreStageStatusText: makeEl('span'),
  pdfjsContainer: makeEl('div'),
  pdfPagesStack: makeEl('div'),
  pdfLiveTheatreBar: makeEl('div'),
  pltbAgentDot: makeEl('span'),
  pltbAgentName: makeEl('span'),
  pltbActionText: makeEl('span'),
  pltbPages: makeEl('span'),
  pltbNliBadge: makeEl('span'),
}};
const fakePageWrap = makeEl('div');
fakePageWrap.dataset.page = '2';
fakePageWrap.isConnected = true;
domById.pdfPagesStack.querySelector = (sel) => (sel && sel.includes('data-page')) ? fakePageWrap : null;
domById.pdfPagesStack.querySelectorAll = (sel) => (sel && sel.includes('pdf-page-wrapper')) ? [fakePageWrap, fakePageWrap] : [];
global.document = {{
  getElementById: (id) => domById[id] || null,
  createElement: makeEl,
  createDocumentFragment: () => makeEl('frag'),
  querySelectorAll: () => [],
}};
global.performance = {{ now: () => Date.now() }};
global.window = {{ devicePixelRatio: 1 }};
global.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 1);
global.cancelAnimationFrame = (id) => clearTimeout(id);

function makeFakePdf(docId) {{
  return {{
    _docId: docId,
    numPages: 10,
    async getPage() {{
      return {{
        getViewport: ({{ scale }}) => ({{ width: 480 * scale, height: 640 * scale, scale }}),
        render: () => ({{ promise: Promise.resolve() }}),
        getTextContent: async () => ({{ items: [] }}),
      }};
    }},
  }};
}}

let sweepCount = 0;
const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async (_run, _meta, preferredDocId) => {{
    const id = preferredDocId || 'doc_a';
    return {{ pdfDoc: makeFakePdf(id), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' }};
  }},
  computeExactHighlightRects: () => {{
    sweepCount += 1;
    return {{
      ribbons: [{{ left: 20, top: 40, width: 120, height: 14 }}],
      figureRect: null,
      clusterBounds: {{ left: 20, top: 40, width: 120, height: 14 }},
    }};
  }},
}});

const stageHost = makeEl('div');
const stage = mod.createInlineLiveMotionStage(stageHost, {{}});
let overlayPaints = 0;
const overlay = mod.createPdfAgentOverlay({{
  getPageSlot: (p) => ({{
    pageDiv: makeEl('div'),
    wrapper: fakePageWrap,
    textLayer: makeEl('div'),
    viewport: {{ width: 480, height: 640 }},
    rendered: true,
  }}),
  computeExactHighlightRects: () => {{
    overlayPaints += 1;
    return {{ ribbons: [{{ left: 10, top: 20, width: 90, height: 12 }}], figureRect: null, clusterBounds: null }};
  }},
}});

(async () => {{
  const meta = {{ documents: [{{ id: 'doc_a', title: 'Paper A' }}, {{ id: 'doc_b', title: 'Paper B' }}] }};
  theatre.setVisible(true);
  theatre.onLiveRunStart({{ id: 'run_u', status: 'processing', document_ids: ['doc_a', 'doc_b'] }}, meta);
  stage.onLiveRunStart({{ id: 'run_u', status: 'processing', document_ids: ['doc_a', 'doc_b'] }}, meta);
  overlay.onLiveRunStart({{ id: 'run_u', status: 'processing' }});

  // Batch 1: event with direct evidence on doc_a page 2 (establishes open PDF + 1 highlight)
  const evEvidence = {{
    event_id: 'ev_1',
    sequence: 1,
    run_id: 'run_u',
    task_id: 't_ev',
    role: 'retrieval',
    event_type: 'task_completed',
    status: 'completed',
    attempt: 1,
    will_retry: false,
    document_id: 'doc_a',
    evidence_refs: [{{ evidence_id: 'e1', document_id: 'doc_a', page: 2, quote: 'Alpha evidence on page 2' }}],
  }};
  const batch1Run = {{
    id: 'run_u',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: {{
      status: 'processing',
      is_finalized: false,
      targets: [{{ evidence_id: 'e_stale_b', document_id: 'doc_b', page: 9, quote: 'Stale doc B target' }}],
      events: [{{ event_id: 'ev_legacy_only', sequence: 99, role: 'writer', node: 'writer_node', step: 1, targets: [{{ document_id: 'doc_b', page: 9, quote: 'Legacy trap' }}] }}],
      motion_events: [evEvidence],
      running_tasks: [],
    }},
  }};
  await theatre.onLiveRunUpdate(batch1Run, meta);
  stage.onLiveRunUpdate(batch1Run, meta);
  overlay.onLiveRunUpdate(batch1Run, {{}});
  await new Promise(r => setTimeout(r, 15));
  const sweepsAfterEvidence = sweepCount;
  const overlayPaintsAfterEv = overlayPaints;
  const docAfterEvidence = theatre.getDebugState().mountedDocId;
  const sidecarAfterEv = mod.pickLiveSidecarTarget(batch1Run, null);

  // Batch 2: Same-role parallel tasks + timeout(a1, will_retry=true) + retried(a2) + late timeout(a1, will_retry=false) + attempt=0 skip/cancel
  const batch2Motion = [
    evEvidence,
    {{ event_id: 'ev_2', sequence: 2, run_id: 'run_u', task_id: 't_p2', role: 'retrieval', event_type: 'task_started', status: 'running', attempt: 1, will_retry: false }},
    {{ event_id: 'ev_3', sequence: 3, run_id: 'run_u', task_id: 't_p1', role: 'retrieval', event_type: 'task_started', status: 'running', attempt: 1, will_retry: false }},
    {{ event_id: 'ev_4', sequence: 4, run_id: 'run_u', task_id: 't_p1', role: 'retrieval', event_type: 'task_timed_out', status: 'retrying', attempt: 1, will_retry: true }},
    {{ event_id: 'ev_5', sequence: 5, run_id: 'run_u', task_id: 't_p1', role: 'retrieval', event_type: 'task_retried', status: 'retrying', attempt: 2, will_retry: false }},
    {{ event_id: 'ev_6', sequence: 6, run_id: 'run_u', task_id: 't_p1', role: 'retrieval', event_type: 'task_timed_out', status: 'timed_out', attempt: 1, will_retry: false }},
    {{ event_id: 'ev_7', sequence: 7, run_id: 'run_u', task_id: 't_skip', role: 'reader', event_type: 'task_skipped', status: 'skipped', attempt: 0, will_retry: false }},
    {{ event_id: 'ev_8', sequence: 8, run_id: 'run_u', task_id: 't_canc', role: 'reader', event_type: 'task_cancelled', status: 'cancelled', attempt: 0, will_retry: false }},
  ];
  const batch2Run = {{
    id: 'run_u',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: {{
      status: 'processing',
      is_finalized: false,
      targets: [{{ evidence_id: 'e_stale_b', document_id: 'doc_b', page: 9, quote: 'Stale doc B target' }}],
      events: [{{ event_id: 'ev_legacy_only', sequence: 99, role: 'writer', node: 'writer_node', step: 2, targets: [{{ document_id: 'doc_b', page: 9, quote: 'Legacy trap' }}] }}],
      motion_events: batch2Motion,
      running_tasks: [
        {{ task_id: 't_p2', role: 'retrieval', status: 'running', attempt: 1 }},
        {{ task_id: 't_p1', role: 'retrieval', status: 'running', attempt: 2 }},
      ],
    }},
  }};

  const norm2 = mod.normalizeMotionEvents(batch2Run, meta);
  await theatre.onLiveRunUpdate(batch2Run, meta);
  stage.onLiveRunUpdate(batch2Run, meta);
  overlay.onLiveRunUpdate(batch2Run, {{}});
  await new Promise(r => setTimeout(r, 15));

  const sweepsAfterRetry = sweepCount;
  const overlayPaintsAfterRetry = overlayPaints;
  const overlayBarTextOnRetry = domById.pltbActionText.textContent;
  const docAfterRetry = theatre.getDebugState().mountedDocId;
  const sidecarOnRetry = mod.pickLiveSidecarTarget(batch2Run, sidecarAfterEv.eventId);
  const dbgAfterBatch2 = theatre.getDebugState();
  const stageActiveBatch2 = stage.getDebugState().activeRoles;

  // Poll 1: DB already 'completed', but live_progress NOT finalized yet (race!) -> MUST wait!
  const racePoll1 = {{
    ...batch2Run,
    status: 'completed',
    final_report: 'Done.',
  }};
  const decisionPoll1 = mod.evaluateLivePollCompletion(racePoll1, {{ graceCount: 0, maxGracePolls: 6 }});
  await theatre.onLiveRunUpdate(racePoll1, meta, {{ awaitingFinalMotion: decisionPoll1.awaitingFinalMotion }});
  stage.onLiveRunUpdate(racePoll1, meta, {{ awaitingFinalMotion: decisionPoll1.awaitingFinalMotion }});
  const liveDuringRace = theatre.getDebugState().isLiveStreaming;

  // Poll 2: Consistent terminal batch arrives with task_completed + run_completed -> MUST ingest & turn off all running states!
  const finalMotion = [
    ...batch2Motion,
    {{ event_id: 'ev_9', sequence: 9, run_id: 'run_u', task_id: 't_p2', role: 'retrieval', event_type: 'task_completed', status: 'completed', attempt: 1, will_retry: false }},
    {{ event_id: 'ev_10', sequence: 10, run_id: 'run_u', task_id: 't_p1', role: 'retrieval', event_type: 'task_completed', status: 'completed', attempt: 2, will_retry: false }},
    {{ event_id: 'ev_11', sequence: 11, run_id: 'run_u', task_id: null, role: 'writer', event_type: 'run_completed', status: 'completed', attempt: 0, will_retry: false }},
  ];
  const racePoll2 = {{
    id: 'run_u',
    status: 'completed',
    final_report: 'Done.',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: {{
      status: 'completed',
      is_finalized: true,
      active_roles: [],
      running_tasks: [],
      events: [{{ event_id: 'ev_11', sequence: 11, role: 'writer', event_type: 'run_completed', status: 'completed' }}],
      motion_events: finalMotion,
    }},
  }};
  const decisionPoll2 = mod.evaluateLivePollCompletion(racePoll2, {{ graceCount: 1, maxGracePolls: 6 }});
  await theatre.onLiveRunUpdate(racePoll2, meta, {{ awaitingFinalMotion: decisionPoll2.awaitingFinalMotion }});
  stage.onLiveRunUpdate(racePoll2, meta, {{ awaitingFinalMotion: decisionPoll2.awaitingFinalMotion }});
  overlay.onLiveRunUpdate(racePoll2, {{ awaitingFinalMotion: decisionPoll2.awaitingFinalMotion }});

  // Capture completed-run assertions BEFORE testing a subsequent cancelled run
  const dbgFinal = theatre.getDebugState();
  const stageDbgFinal = stage.getDebugState();
  const stageActiveNodesAfterDone = stageHost._stage._nodes.filter(
    n => n.classList.contains('is-active') || n.classList.contains('is-pulsing') || n.classList.contains('is-predicted')
  ).length;
  stage.syncActiveNodes([]);
  const stageActiveAfterEmptyCall = stage.getDebugState().activeRoles;

  // Open InlineLiveMotionStage log drawer -> verify unified MotionEvent timeline (Lần 1, Lần 2, single run_completed, zero Lần 0)
  stageHost._stage._lt.click();
  const stageFeedHtml = stageHost._stage._af.innerHTML;
  const stageFeedDisplay = stageHost._stage._af.style.display;

  // Verify cancelled Theatre run resets prior ingestedEvents, shuts off pulse, clears LIVE STREAM badge, and hides all cursors
  const cancelRun = {{
    id: 'run_cancel_ui',
    status: 'cancelled',
    document_ids: ['doc_a'],
    live_progress: {{
      status: 'cancelled',
      is_finalized: true,
      active_roles: [],
      running_tasks: [],
      motion_events: [
        {{ event_id: 'c_1', sequence: 1, run_id: 'run_cancel_ui', task_id: null, role: 'supervisor', event_type: 'run_started', status: 'running', attempt: 0, will_retry: false }},
        {{ event_id: 'c_2', sequence: 2, run_id: 'run_cancel_ui', task_id: 't_c', role: 'retrieval', event_type: 'task_started', status: 'running', attempt: 1, will_retry: false }},
        {{ event_id: 'c_3', sequence: 3, run_id: 'run_cancel_ui', task_id: 't_c', role: 'retrieval', event_type: 'task_cancelled', status: 'cancelled', attempt: 1, will_retry: false }},
        {{ event_id: 'c_4', sequence: 4, run_id: 'run_cancel_ui', task_id: null, role: 'supervisor', event_type: 'run_cancelled', status: 'cancelled', attempt: 0, will_retry: false }},
      ],
    }},
  }};
  theatre.onLiveRunStart({{ id: 'run_cancel_ui', status: 'processing', document_ids: ['doc_a'] }}, meta);
  await theatre.onLiveRunUpdate(cancelRun, meta);
  const cancelTheatreIds = theatre.getDebugState().ingestedEvents.map(e => e.event_id);
  const cancelBannerHtml = domById.theatreWaitingBanner.innerHTML;
  const cancelMetaHtml = domById.theatreManuscriptMeta.innerHTML;
  const cancelStageDotRunning = domById.theatreStageDot.classList.contains('running');
  const cancelVisibleCursors = domById.theatrePdfStack.children
    .flatMap(ch => ch.children || [])
    .filter(c => c.dataset && c.dataset.agent && !c.classList.contains('is-hidden')).length;
  stage.onLiveRunUpdate(cancelRun, meta);
  const cancelStageFeedHtml = stageHost._stage._af.innerHTML;

  const decisionImmediate = mod.evaluateLivePollCompletion({{ id: 'r_imm', status: 'completed', live_progress: null }}, {{ graceCount: 0, maxGracePolls: 6 }});
  const decisionGraceTimeout = mod.evaluateLivePollCompletion(racePoll1, {{ graceCount: 6, maxGracePolls: 6 }});

  console.log(JSON.stringify({{
    normIds: norm2.map(e => e.event_id),
    theatreIdsBatch2: dbgAfterBatch2.ingestedEvents.map(e => e.event_id),
    normSeqs: norm2.map(e => e.sequence),
    theatreSeqsBatch2: dbgAfterBatch2.ingestedEvents.map(e => e.sequence),
    feedRowsBatch2: dbgAfterBatch2.liveFeedItems.map(f => ({{
      rowKey: f.rowKey, attemptLabel: f.attemptLabel, statusLabel: f.statusLabel, detail: f.detail,
    }})),
    sweepsAfterEvidence,
    sweepsAfterRetry,
    overlayPaintsAfterEv,
    overlayPaintsAfterRetry,
    overlayBarTextOnRetry,
    docAfterEvidence,
    docAfterRetry,
    sidecarOnRetry,
    stageActiveBatch2,
    decisionPoll1,
    liveDuringRace,
    decisionPoll2,
    stageFeedDisplay,
    stageFeedHtml,
    cancelBannerHtml,
    cancelMetaHtml,
    cancelStageDotRunning,
    cancelVisibleCursors,
    cancelStageFeedHtml,
    cancelTheatreIds,
    finalTheatreIds: dbgFinal.ingestedEvents.map(e => e.event_id),
    finalTheatreSeqs: dbgFinal.ingestedEvents.map(e => e.sequence),
    finalLiveStreaming: dbgFinal.isLiveStreaming,
    finalTheatreActiveRoles: dbgFinal.activeRoles,
    finalStageActiveRoles: stageDbgFinal.activeRoles,
    stageActiveNodesAfterDone,
    stageActiveAfterEmptyCall,
    decisionImmediate,
    decisionGraceTimeout,
  }}));
  process.exit(0);
}})();
""")
    # 1. Theatre and MotionEventNormalizer receive IDENTICAL stream (same IDs and sequences)
    assert data["theatreIdsBatch2"] == data["normIds"]
    assert data["theatreSeqsBatch2"] == data["normSeqs"] == [1, 2, 3, 4, 5, 6, 7, 8]

    # 2. Separate rows for attempt 1 vs attempt 2; attempt 1 updated in place on late timeout; attempt=0 shows no "Lần 0"
    rows = {r["rowKey"]: r for r in data["feedRowsBatch2"]}
    assert "task:r0:t_p1:a1" in rows and "task:r0:t_p1:a2" in rows
    assert rows["task:r0:t_p1:a1"]["attemptLabel"] == "Lần 1"
    assert rows["task:r0:t_p1:a2"]["attemptLabel"] == "Lần 2"
    assert rows["task:r0:t_p1:a1"]["statusLabel"] == "Hết thời gian"
    assert rows["task:r0:t_p1:a2"]["statusLabel"] == "Đang chạy"
    assert rows["task:r0:t_skip:a0"]["statusLabel"] == "Đã bỏ qua"
    assert rows["task:r0:t_canc:a0"]["statusLabel"] == "Đã hủy trước khi chạy"
    assert all("Lần 0" not in (r["attemptLabel"] + " " + r["detail"]) for r in data["feedRowsBatch2"])

    # 3. Lifecycle/retry events do NOT steal stale lp.targets or switch the open PDF
    assert data["sweepsAfterEvidence"] >= 1
    assert data["sweepsAfterRetry"] == data["sweepsAfterEvidence"]
    assert data["overlayPaintsAfterEv"] == 1
    assert data["overlayPaintsAfterRetry"] == 1
    assert data["docAfterEvidence"] == "doc_a"
    assert data["docAfterRetry"] == "doc_a"
    assert data["sidecarOnRetry"] is None
    assert data["stageActiveBatch2"] == ["retrieval"]

    # 4. Terminal polling race: Poll 1 waits with true DB status untouched; Poll 2 stops and shuts off ALL running states
    assert data["decisionPoll1"]["isTerminal"] is True
    assert data["decisionPoll1"]["awaitingFinalMotion"] is True
    assert data["decisionPoll1"]["shouldStopPolling"] is False
    assert data["liveDuringRace"] is True

    assert data["decisionPoll2"]["shouldStopPolling"] is True
    assert data["decisionPoll2"]["isConsistentTerminal"] is True
    assert data["finalTheatreIds"] == [f"ev_{i}" for i in range(1, 12)]
    assert data["finalTheatreSeqs"] == list(range(1, 12))
    assert data["finalLiveStreaming"] is False
    assert data["finalTheatreActiveRoles"] == []
    assert data["finalStageActiveRoles"] == []
    assert data["stageActiveNodesAfterDone"] == 0
    assert data["stageActiveAfterEmptyCall"] == []

    # 5. Immediate-terminal no-motion run stops immediately; grace cap stops cleanly with timelineIncomplete
    assert data["decisionImmediate"]["shouldStopPolling"] is True
    assert data["decisionImmediate"]["hasMotionStream"] is False
    assert data["decisionGraceTimeout"]["shouldStopPolling"] is True
    assert data["decisionGraceTimeout"]["timedOutAwaitingFinalMotion"] is True

    # 6. InlineLiveMotionStage unified log drawer & AgentTheatre cancelled cleanup
    assert data["stageFeedDisplay"] == "flex"
    assert "Lần 1" in data["stageFeedHtml"] and "Lần 2" in data["stageFeedHtml"]
    assert "Lần 0" not in data["stageFeedHtml"]
    assert data["stageFeedHtml"].count("Hoàn tất phiên nghiên cứu") == 1

    assert "theatre-live-pulse" not in data["cancelBannerHtml"]
    assert "LIVE STREAM" not in data["cancelMetaHtml"]
    assert "Đã hủy" in data["cancelMetaHtml"]
    assert data["cancelStageDotRunning"] is False
    assert data["cancelVisibleCursors"] == 0
    assert data["cancelTheatreIds"] == ["c_1", "c_2", "c_3", "c_4"]
    assert data["cancelStageFeedHtml"].count("Đã hủy phiên nghiên cứu") == 1


_LIVE_DOM_SHIM = r"""
function makeEl(tag) {
  const el = {
    tagName: tag.toUpperCase(),
    dataset: {},
    style: { setProperty() {} },
    children: [],
    parentNode: null,
    clientWidth: 480,
    clientHeight: 640,
    offsetTop: 0,
    offsetHeight: 600,
    scrollTop: 0,
    _html: '',
    _text: '',
    _attrs: {},
    _classes: new Set(),
    set className(v) {
      el._classes = new Set(String(v || '').trim().split(/\s+/).filter(Boolean));
    },
    get className() {
      return Array.from(el._classes).join(' ');
    },
    classList: {
      add(...c) { c.forEach(x => el._classes.add(x)); },
      remove(...c) { c.forEach(x => el._classes.delete(x)); },
      toggle(c, f) { if (f === undefined) { if (el._classes.has(c)) el._classes.delete(c); else el._classes.add(c); } else if (f) el._classes.add(c); else el._classes.delete(c); },
      contains(c) { return el._classes.has(c); },
    },
    setAttribute(k, v) { el._attrs[k] = String(v); },
    getAttribute(k) { return el._attrs[k] || null; },
    _listeners: {},
    addEventListener(type, fn) {
      if (!el._listeners[type]) el._listeners[type] = [];
      el._listeners[type].push(fn);
    },
    click() {
      (el._listeners.click || []).forEach(fn => fn({ stopPropagation() {} }));
    },
    closest() { return null; },
    appendChild(child) { child.parentNode = el; el.children.push(child); return child; },
    append(...kids) { kids.forEach(k => el.appendChild(k)); },
    getContext() { return { save() {}, restore() {}, clearRect() {}, scale() {}, setTransform() {} }; },
    remove() {},
    querySelector(sel) {
      if (sel === '.inline-live-stage') return el._stage || (el._stage = makeEl('div'));
      if (sel === '.ils-evidence-chips') return el._chips || (el._chips = makeEl('div'));
      if (sel === '.ils-status-badge') return el._sb || (el._sb = makeEl('span'));
      if (sel === '.ils-status-label') return el._sl || (el._sl = makeEl('span'));
      if (sel === '.ils-hub-mode') return el._hm || (el._hm = makeEl('span'));
      if (sel === '.ils-round-pill') return el._rp || (el._rp = makeEl('span'));
      if (sel === '.ils-handoff-arc') return el._ha || (el._ha = makeEl('span'));
      if (sel === '.ils-step-counter') return el._sc || (el._sc = makeEl('span'));
      if (sel === '.ils-spoke-flow') return el._sf || (el._sf = makeEl('line'));
      if (sel === '.ils-handoff-svg-arc') return el._hsa || (el._hsa = makeEl('path'));
      if (sel === '.ils-cursor') return el._cur || (el._cur = makeEl('div'));
      if (sel === '.ils-spotlight') return el._sp || (el._sp = makeEl('div'));
      if (sel === '.ils-spotlight-agent') return el._spa || (el._spa = makeEl('span'));
      if (sel === '.ils-spotlight-dur') return el._spd || (el._spd = makeEl('span'));
      if (sel === '.ils-spotlight-metrics') return el._spm || (el._spm = makeEl('div'));
      if (sel === '.ils-spotlight-title') return el._spt || (el._spt = makeEl('div'));
      if (sel === '.ils-activity-feed') return el._af || (el._af = makeEl('div'));
      if (sel === '[data-ils-action="toggle-log"]') return el._lt || (el._lt = makeEl('button'));
      return makeEl('div');
    },
    querySelectorAll(sel) {
      if (sel === '.ils-node') {
        if (!el._nodes) {
          const roles = ['supervisor', 'scout', 'retrieval', 'reader', 'summarizer', 'fact_checker', 'writer'];
          el._nodes = roles.map(r => { const n = makeEl('button'); n.dataset.role = r; return n; });
        }
        return el._nodes;
      }
      return [];
    },
    set innerHTML(v) { el._html = String(v); if (el === domById.theatrePdfStack) el.children = []; },
    get innerHTML() { return el._html; },
    set textContent(v) { el._text = String(v); },
    get textContent() { return el._text; },
  };
  return el;
}

const domById = {
  agentTheatreView: makeEl('section'),
  theatrePdfStack: makeEl('div'),
  theatrePdfScroll: makeEl('div'),
  theatrePdfDocName: makeEl('span'),
  theatrePdfPageInd: makeEl('span'),
  theatreWaitingBanner: makeEl('div'),
  theatreManuscriptKicker: makeEl('div'),
  theatreManuscriptMeta: makeEl('div'),
  theatreStageDot: makeEl('span'),
  theatreStageStatusText: makeEl('span'),
  theatreStagePageSync: makeEl('span'),
  pdfjsContainer: makeEl('div'),
  pdfPagesStack: makeEl('div'),
  pdfLiveTheatreBar: makeEl('div'),
  pltbAgentDot: makeEl('span'),
  pltbAgentName: makeEl('span'),
  pltbActionText: makeEl('span'),
  pltbPages: makeEl('span'),
  pltbNliBadge: makeEl('span'),
};
const fakePageWrap = makeEl('div');
fakePageWrap.dataset.page = '5';
fakePageWrap.isConnected = true;
domById.pdfPagesStack.querySelector = (sel) => (sel && sel.includes('data-page')) ? fakePageWrap : null;
domById.pdfPagesStack.querySelectorAll = (sel) => (sel && sel.includes('pdf-page-wrapper')) ? [fakePageWrap, fakePageWrap, fakePageWrap, fakePageWrap, fakePageWrap] : [];
global.document = {
  getElementById: (id) => domById[id] || null,
  createElement: makeEl,
  createDocumentFragment: () => makeEl('frag'),
  querySelectorAll: () => [],
};
global.performance = { now: () => Date.now() };
global.window = { devicePixelRatio: 1 };
global.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 1);
global.cancelAnimationFrame = (id) => clearTimeout(id);

function makeFakePdf(docId, numPages = 10) {
  return {
    _docId: docId,
    numPages,
    async getPage() {
      return {
        getViewport: ({ scale }) => ({ width: 480 * scale, height: 640 * scale, scale }),
        render: () => ({ promise: Promise.resolve() }),
        getTextContent: async () => ({ items: [] }),
      };
    },
  };
}
"""


# ---------------------------------------------------------------------------
# 17. Over-80 events keeps all still-running agents lit via backend snapshot,
#     and explicit empty snapshot arrays override stale buffered events
# ---------------------------------------------------------------------------
def test_17_over_80_events_keeps_all_running_agents():
    svc = ResearchRunService()
    run_id = "run_over_80_events"
    svc._record_live_progress(run_id, _build_initial_live_progress(run_id, "Long run >80 events", []))

    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, task_id="t_reader", role="reader", event_type="task_started", status="running", attempt=1),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, task_id="t_sum", role="summarizer", event_type="task_started", status="running", attempt=1),
    )
    for idx in range(45):
        tid = f"t_ret_{idx}"
        svc._on_live_motion_event(
            run_id,
            build_motion_event(run_id=run_id, task_id=tid, role="retrieval", event_type="task_started", status="running", attempt=1),
        )
        svc._on_live_motion_event(
            run_id,
            build_motion_event(run_id=run_id, task_id=tid, role="retrieval", event_type="task_completed", status="completed", attempt=1),
        )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, task_id="t_ret_live", role="retrieval", event_type="task_started", status="running", attempt=1),
    )

    lp = svc.get_live_progress(run_id)
    assert lp is not None
    assert len(lp["motion_events"]) == 80
    evicted_check = {e.get("task_id") for e in lp["motion_events"]}
    assert "t_reader" not in evicted_check and "t_sum" not in evicted_check
    assert {rt["role"] for rt in lp["running_tasks"]} == {"reader", "summarizer", "retrieval"}
    assert set(lp["active_roles"]) == {"reader", "summarizer", "retrieval"}

    run_payload = {"id": run_id, "status": "processing", "live_progress": lp}
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + f"""
const run = {json.dumps(run_payload)};
const norm = mod.normalizeMotionEvents(run);
const ms = mod.reduceLiveMotionState(norm, run.live_progress, 'processing');
const host = makeEl('div');
const stage = mod.createInlineLiveMotionStage(host, {{}});
stage.onLiveRunUpdate(run, {{}});
const stageDbg = stage.getDebugState();

// Snapshot precedence test: explicit empty arrays MUST override stale start events in motion_events
const staleReopenedRun = {{
  id: 'run_snap_precedence',
  status: 'processing',
  live_progress: {{
    status: 'processing',
    running_tasks: [],
    queued_tasks: [],
    retrying_tasks: [],
    next_active_roles: [],
    next_activity_source: 'idle',
    motion_events: [
      {{ event_id: 'e_1', sequence: 1, task_id: 't_r', role: 'reader', event_type: 'task_completed', status: 'completed', attempt: 1 }},
      {{ event_id: 'e_2', sequence: 2, task_id: 't_r', role: 'reader', event_type: 'task_started', status: 'running', attempt: 1 }},
    ],
  }},
}};
const msEmptySnap = mod.reduceLiveMotionState(
  mod.normalizeMotionEvents(staleReopenedRun),
  staleReopenedRun.live_progress,
  'processing'
);

// Non-empty queued_tasks & retrying_tasks snapshots also win over events
const retrySnapRun = {{
  id: 'run_retry_snap',
  status: 'processing',
  live_progress: {{
    status: 'processing',
    running_tasks: [],
    queued_tasks: [{{ task_id: 'q1', role: 'summarizer', attempt: 0 }}],
    retrying_tasks: [{{ task_id: 'w1', role: 'fact_checker', attempt: 1 }}],
    motion_events: [],
  }},
}};
const msRetrySnap = mod.reduceLiveMotionState([], retrySnapRun.live_progress, 'processing');

console.log(JSON.stringify({{
  msActiveRoles: ms.activeRoles,
  msActiveSource: ms.activeSource,
  msRunningRoles: ms.runningTasks.map(t => t.role),
  stageActiveRoles: stageDbg.activeRoles,
  emptySnapRunning: msEmptySnap.runningTasks,
  emptySnapQueued: msEmptySnap.queuedTasks,
  emptySnapRetrying: msEmptySnap.waitingRetryTasks,
  emptySnapActive: msEmptySnap.activeRoles,
  retrySnapQueued: msRetrySnap.queuedTasks.map(t => t.role),
  retrySnapWaiting: msRetrySnap.waitingRetryTasks.map(t => t.role),
  retrySnapSource: msRetrySnap.activeSource,
}}));
"""
    )
    assert set(data["msActiveRoles"]) == {"reader", "summarizer", "retrieval"}
    assert data["msActiveSource"] == "actual"
    assert set(data["msRunningRoles"]) == {"reader", "summarizer", "retrieval"}
    assert set(data["stageActiveRoles"]) == {"reader", "summarizer", "retrieval"}

    assert data["emptySnapRunning"] == []
    assert data["emptySnapQueued"] == []
    assert data["emptySnapRetrying"] == []
    assert data["emptySnapActive"] == []

    assert data["retrySnapQueued"] == ["summarizer"]
    assert data["retrySnapWaiting"] == ["fact_checker"]
    assert data["retrySnapSource"] == "waiting_retry"


# ---------------------------------------------------------------------------
# 18. Late events after completion/retry vs valid same-attempt transitions
#     on backend, reducer fallback, and Theatre liveFeedItems
# ---------------------------------------------------------------------------
def test_18_late_events_and_same_attempt_transitions():
    # 18a. Attempt 2 completed -> late attempt-1 timeouts & late starts MUST NOT re-open task
    svc = ResearchRunService()
    run_a = "run_t18_a"
    svc._record_live_progress(run_a, _build_initial_live_progress(run_a, "Late timeout after completion", []))
    evs_a = [
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_created", status="queued", attempt=0),
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_started", status="running", attempt=1),
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_timed_out", status="retrying", attempt=1, will_retry=True),
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_retried", status="retrying", attempt=2),
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_completed", status="completed", attempt=2),
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_timed_out", status="retrying", attempt=1, will_retry=True),
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_timed_out", status="timed_out", attempt=1, will_retry=False),
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_started", status="running", attempt=1),
        build_motion_event(run_id=run_a, task_id="t_late", role="reader", event_type="task_started", status="running", attempt=2),
    ]
    snaps_a = []
    for ev in evs_a:
        svc._on_live_motion_event(run_a, ev)
        cur = svc.get_live_progress(run_a)
        snaps_a.append({
            "running": [(t["task_id"], t["attempt"]) for t in cur["running_tasks"]],
            "retrying": [(t["task_id"], t["attempt"]) for t in cur["retrying_tasks"]],
            "queued": [t["task_id"] for t in cur["queued_tasks"]],
            "active_roles": cur["active_roles"],
        })

    assert snaps_a[0] == {"running": [], "retrying": [], "queued": ["t_late"], "active_roles": []}
    assert snaps_a[1] == {"running": [("t_late", 1)], "retrying": [], "queued": [], "active_roles": ["reader"]}
    assert snaps_a[2] == {"running": [], "retrying": [("t_late", 1)], "queued": [], "active_roles": []}
    assert snaps_a[3] == {"running": [("t_late", 2)], "retrying": [], "queued": [], "active_roles": ["reader"]}
    for idx in range(4, 9):
        assert snaps_a[idx] == {"running": [], "retrying": [], "queued": [], "active_roles": []}, f"Step {idx} failed: {snaps_a[idx]}"
    lp_a = svc.get_live_progress(run_a)

    # 18b. Valid same-attempt transition: timeout(1, will_retry=True) -> timeout(1, will_retry=False) closes waiting_retry
    run_b = "run_t18_b"
    svc._record_live_progress(run_b, _build_initial_live_progress(run_b, "Cancel waiting_retry", []))
    evs_b = [
        build_motion_event(run_id=run_b, task_id="t_cancel_retry", role="reader", event_type="task_started", status="running", attempt=1),
        build_motion_event(run_id=run_b, task_id="t_cancel_retry", role="reader", event_type="task_timed_out", status="retrying", attempt=1, will_retry=True),
        build_motion_event(run_id=run_b, task_id="t_cancel_retry", role="reader", event_type="task_timed_out", status="timed_out", attempt=1, will_retry=False),
        build_motion_event(run_id=run_b, task_id="t_cancel_retry", role="reader", event_type="task_started", status="running", attempt=1),
        build_motion_event(run_id=run_b, task_id="t_cancel_retry", role="reader", event_type="task_timed_out", status="retrying", attempt=1, will_retry=True),
    ]
    snaps_b = []
    for ev in evs_b:
        svc._on_live_motion_event(run_b, ev)
        cur = svc.get_live_progress(run_b)
        snaps_b.append((cur["running_tasks"], cur["retrying_tasks"], cur["active_roles"]))
    assert len(snaps_b[0][0]) == 1 and snaps_b[0][1] == [] and snaps_b[0][2] == ["reader"]
    assert snaps_b[1][0] == [] and len(snaps_b[1][1]) == 1 and snaps_b[1][2] == []
    assert snaps_b[2] == ([], [], [])
    assert snaps_b[3] == ([], [], [])
    assert snaps_b[4] == ([], [], [])
    lp_b = svc.get_live_progress(run_b)

    # 18c. Stale same-attempt started(1) after timeout(1, will_retry=True) ignored; retried(2) succeeds
    run_c = "run_t18_c"
    svc._record_live_progress(run_c, _build_initial_live_progress(run_c, "Stale started after timeout", []))
    evs_c = [
        build_motion_event(run_id=run_c, task_id="t_stale_s1", role="reader", event_type="task_started", status="running", attempt=1),
        build_motion_event(run_id=run_c, task_id="t_stale_s1", role="reader", event_type="task_timed_out", status="retrying", attempt=1, will_retry=True),
        build_motion_event(run_id=run_c, task_id="t_stale_s1", role="reader", event_type="task_started", status="running", attempt=1),
        build_motion_event(run_id=run_c, task_id="t_stale_s1", role="reader", event_type="task_retried", status="retrying", attempt=2),
    ]
    snaps_c = []
    for ev in evs_c:
        svc._on_live_motion_event(run_c, ev)
        cur = svc.get_live_progress(run_c)
        snaps_c.append(([(t["task_id"], t["attempt"]) for t in cur["running_tasks"]], [(t["task_id"], t["attempt"]) for t in cur["retrying_tasks"]], cur["active_roles"]))
    assert snaps_c[1] == ([], [("t_stale_s1", 1)], [])
    assert snaps_c[2] == ([], [("t_stale_s1", 1)], [])
    assert snaps_c[3] == ([("t_stale_s1", 2)], [], ["reader"])
    lp_c = svc.get_live_progress(run_c)

    # 18d. Late started(1) arriving after completed(1) MUST NOT re-open task or revert timeline row
    run_d = "run_t18_d"
    svc._record_live_progress(run_d, _build_initial_live_progress(run_d, "Late start after completion", []))
    for ev in [
        build_motion_event(run_id=run_d, task_id="t_done", role="reader", event_type="task_started", status="running", attempt=1),
        build_motion_event(run_id=run_d, task_id="t_done", role="reader", event_type="task_completed", status="completed", attempt=1),
        build_motion_event(run_id=run_d, task_id="t_done", role="reader", event_type="task_started", status="running", attempt=1),
    ]:
        svc._on_live_motion_event(run_d, ev)
    lp_d = svc.get_live_progress(run_d)
    assert lp_d["running_tasks"] == [] and lp_d["active_roles"] == []

    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + f"""
const mA = {json.dumps(lp_a["motion_events"])};
const mB = {json.dumps(lp_b["motion_events"])};
const mC = {json.dumps(lp_c["motion_events"])};
const mD = {json.dumps(lp_d["motion_events"])};

const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async () => ({{ pdfDoc: makeFakePdf('doc_a'), docId: 'doc_a', docName: 'Paper A' }}),
}});
theatre.setVisible(true);

(async () => {{
  // 18a frontend fallback (legacy payload without running_tasks/retrying_tasks) + Theatre feed
  const normA = mod.normalizeMotionEvents({{ id: 'rA', status: 'processing', motion_events: mA }});
  const msA = mod.reduceLiveMotionState(normA, {{ status: 'processing' }}, 'processing');
  theatre.onLiveRunStart({{ id: 'rA', status: 'processing' }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'rA', status: 'processing', live_progress: {{ status: 'processing', motion_events: mA }} }}, {{}});
  const feedA = Object.fromEntries(theatre.getDebugState().liveFeedItems.map(i => [i.rowKey, i]));

  // 18b step-by-step frontend fallback & Theatre feed (index 0 is run_started)
  const msBWait = mod.reduceLiveMotionState(mod.normalizeMotionEvents({{ id: 'rB', status: 'processing', motion_events: mB.slice(0, 3) }}), null, 'processing');
  const msBClosed = mod.reduceLiveMotionState(mod.normalizeMotionEvents({{ id: 'rB', status: 'processing', motion_events: mB.slice(0, 4) }}), null, 'processing');
  const msBAfterLate = mod.reduceLiveMotionState(mod.normalizeMotionEvents({{ id: 'rB', status: 'processing', motion_events: mB }}), null, 'processing');
  theatre.onLiveRunStart({{ id: 'rB', status: 'processing' }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'rB', status: 'processing', live_progress: {{ status: 'processing', motion_events: mB.slice(0, 3) }} }}, {{}});
  const feedBWait = theatre.getDebugState().liveFeedItems.find(i => i.rowKey === 'task:r0:t_cancel_retry:a1');
  await theatre.onLiveRunUpdate({{ id: 'rB', status: 'processing', live_progress: {{ status: 'processing', motion_events: mB }} }}, {{}});
  const feedBFinal = theatre.getDebugState().liveFeedItems.find(i => i.rowKey === 'task:r0:t_cancel_retry:a1');

  // 18c step-by-step frontend fallback & Theatre feed (mC[0..3] includes stale started(1))
  const msCAfterLate = mod.reduceLiveMotionState(mod.normalizeMotionEvents({{ id: 'rC', status: 'processing', motion_events: mC.slice(0, 4) }}), null, 'processing');
  const msCRetry = mod.reduceLiveMotionState(mod.normalizeMotionEvents({{ id: 'rC', status: 'processing', motion_events: mC }}), null, 'processing');
  theatre.onLiveRunStart({{ id: 'rC', status: 'processing' }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'rC', status: 'processing', live_progress: {{ status: 'processing', motion_events: mC.slice(0, 4) }} }}, {{}});
  const feedCAfterLate = theatre.getDebugState().liveFeedItems.find(i => i.rowKey === 'task:r0:t_stale_s1:a1');

  // 18d both snapshot=[] and fallback + Theatre feed
  const normD = mod.normalizeMotionEvents({{ id: 'rD', status: 'processing', motion_events: mD }});
  const msDSnap = mod.reduceLiveMotionState(normD, {{ status: 'processing', running_tasks: [], queued_tasks: [], retrying_tasks: [] }}, 'processing');
  const msDFallback = mod.reduceLiveMotionState(normD, null, 'processing');
  theatre.onLiveRunStart({{ id: 'rD', status: 'processing' }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'rD', status: 'processing', live_progress: {{ status: 'processing', running_tasks: [], motion_events: mD }} }}, {{}});
  const feedD = theatre.getDebugState().liveFeedItems.find(i => i.rowKey === 'task:r0:t_done:a1');

  console.log(JSON.stringify({{
    msA: {{ run: msA.runningTasks, retry: msA.waitingRetryTasks, active: msA.activeRoles, rowA2: msA.timelineRows.find(r => r.rowKey === 'task:r0:t_late:a2')?.phase }},
    feedAA2: feedA['task:r0:t_late:a2'] || null,
    msBWait: {{ run: msBWait.runningTasks.length, retry: msBWait.waitingRetryTasks.length, row: msBWait.timelineRows.find(r => r.rowKey === 'task:r0:t_cancel_retry:a1')?.phase }},
    msBClosed: {{ run: msBClosed.runningTasks.length, retry: msBClosed.waitingRetryTasks.length, row: msBClosed.timelineRows.find(r => r.rowKey === 'task:r0:t_cancel_retry:a1')?.phase }},
    msBAfterLate: {{ run: msBAfterLate.runningTasks.length, retry: msBAfterLate.waitingRetryTasks.length, row: msBAfterLate.timelineRows.find(r => r.rowKey === 'task:r0:t_cancel_retry:a1')?.phase }},
    feedBWait: feedBWait?.phase || null,
    feedBFinal: feedBFinal || null,
    msCAfterLate: {{ run: msCAfterLate.runningTasks.length, retry: msCAfterLate.waitingRetryTasks.length, row: msCAfterLate.timelineRows.find(r => r.rowKey === 'task:r0:t_stale_s1:a1')?.phase }},
    msCRetry: {{ run: msCRetry.runningTasks, retry: msCRetry.waitingRetryTasks.length, rowA2: msCRetry.timelineRows.find(r => r.rowKey === 'task:r0:t_stale_s1:a2')?.phase }},
    feedCAfterLate: feedCAfterLate?.phase || null,
    msDSnap: {{ run: msDSnap.runningTasks, active: msDSnap.activeRoles, row: msDSnap.timelineRows.find(r => r.rowKey === 'task:r0:t_done:a1')?.phase }},
    msDFallback: {{ run: msDFallback.runningTasks, active: msDFallback.activeRoles, row: msDFallback.timelineRows.find(r => r.rowKey === 'task:r0:t_done:a1')?.phase }},
    feedD: feedD || null,
  }}));
  process.exit(0);
}})();
"""
    )
    assert data["msA"]["run"] == [] and data["msA"]["retry"] == [] and data["msA"]["active"] == []
    assert data["msA"]["rowA2"] == "completed"
    assert data["feedAA2"]["phase"] == "completed" and data["feedAA2"]["statusLabel"] == "Hoàn thành"

    assert data["msBWait"] == {"run": 0, "retry": 1, "row": "waiting_retry"}
    assert data["msBClosed"] == {"run": 0, "retry": 0, "row": "timed_out"}
    assert data["msBAfterLate"] == {"run": 0, "retry": 0, "row": "timed_out"}
    assert data["feedBWait"] == "waiting_retry"
    assert data["feedBFinal"]["phase"] == "timed_out" and data["feedBFinal"]["statusLabel"] == "Hết thời gian"

    assert data["msCAfterLate"] == {"run": 0, "retry": 1, "row": "waiting_retry"}
    assert len(data["msCRetry"]["run"]) == 1 and data["msCRetry"]["run"][0]["attempt"] == 2
    assert data["msCRetry"]["retry"] == 0 and data["msCRetry"]["rowA2"] == "running"
    assert data["feedCAfterLate"] == "waiting_retry"

    assert data["msDSnap"] == {"run": [], "active": [], "row": "completed"}
    assert data["msDFallback"] == {"run": [], "active": [], "row": "completed"}
    assert data["feedD"]["phase"] == "completed" and data["feedD"]["statusLabel"] == "Hoàn thành"


# ---------------------------------------------------------------------------
# 19. Same task_id reused across rounds stays independent in both state
#     maps and timeline rows
# ---------------------------------------------------------------------------
def test_19_same_task_id_new_round_runs():
    svc = ResearchRunService()
    run_id = "run_reuse_tid_rounds"
    svc._record_live_progress(run_id, _build_initial_live_progress(run_id, "Reuse task_id across rounds", []))

    for ev in [
        build_motion_event(run_id=run_id, task_id="doc_fanout_1", role="retrieval", event_type="task_created", status="queued", attempt=0, round_index=0),
        build_motion_event(run_id=run_id, task_id="doc_fanout_1", role="retrieval", event_type="task_started", status="running", attempt=1, round_index=0),
        build_motion_event(run_id=run_id, task_id="doc_fanout_1", role="retrieval", event_type="task_completed", status="completed", attempt=1, round_index=0),
        build_motion_event(run_id=run_id, task_id="doc_fanout_1", role="retrieval", event_type="task_created", status="queued", attempt=0, round_index=1),
        build_motion_event(run_id=run_id, task_id="doc_fanout_1", role="retrieval", event_type="task_started", status="running", attempt=1, round_index=1),
        build_motion_event(run_id=run_id, task_id="doc_fanout_1", role="retrieval", event_type="task_timed_out", status="retrying", attempt=1, will_retry=True, round_index=0),
        build_motion_event(run_id=run_id, task_id="doc_fanout_1", role="retrieval", event_type="task_timed_out", status="timed_out", attempt=1, will_retry=False, round_index=0),
    ]:
        svc._on_live_motion_event(run_id, ev)

    lp = svc.get_live_progress(run_id)
    assert lp is not None
    assert len(lp["running_tasks"]) == 1
    assert lp["running_tasks"][0]["task_id"] == "doc_fanout_1"
    assert lp["running_tasks"][0]["round_index"] == 1
    assert lp["running_tasks"][0]["attempt"] == 1
    assert lp["queued_tasks"] == []
    assert lp["retrying_tasks"] == []
    assert lp["active_roles"] == ["retrieval"]

    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + f"""
const mEvs = {json.dumps(lp["motion_events"])};
const norm = mod.normalizeMotionEvents({{ id: 'r_round', status: 'processing', motion_events: mEvs }});
const msFallback = mod.reduceLiveMotionState(norm, null, 'processing');

const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async () => ({{ pdfDoc: makeFakePdf('doc_a'), docId: 'doc_a', docName: 'Paper A' }}),
}});
theatre.setVisible(true);
(async () => {{
  theatre.onLiveRunStart({{ id: 'r_round', status: 'processing' }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'r_round', status: 'processing', live_progress: {{ status: 'processing', motion_events: mEvs }} }}, {{}});
  const feed = Object.fromEntries(theatre.getDebugState().liveFeedItems.map(i => [i.rowKey, i]));
  console.log(JSON.stringify({{
    running: msFallback.runningTasks,
    retrying: msFallback.waitingRetryTasks,
    active: msFallback.activeRoles,
    rows: Object.fromEntries(msFallback.timelineRows.map(r => [r.rowKey, r.phase])),
    feedKeys: Object.keys(feed),
    feedR0: feed['task:r0:doc_fanout_1:a1']?.phase || null,
    feedR1: feed['task:r1:doc_fanout_1:a1']?.phase || null,
  }}));
  process.exit(0);
}})();
"""
    )
    assert len(data["running"]) == 1
    assert data["running"][0]["task_id"] == "doc_fanout_1"
    assert data["running"][0]["round_index"] == 1
    assert data["running"][0]["attempt"] == 1
    assert data["retrying"] == []
    assert data["active"] == ["retrieval"]
    assert data["rows"]["task:r0:doc_fanout_1:a1"] == "completed"
    assert data["rows"]["task:r1:doc_fanout_1:a1"] == "running"
    assert "task:r1:doc_fanout_1:a0" not in data["rows"]
    assert data["feedR0"] == "completed"
    assert data["feedR1"] == "running"
    assert "task:r1:doc_fanout_1:a0" not in data["feedKeys"]


# ---------------------------------------------------------------------------
# 20. Page-only event switches to Paper B page 5 WITHOUT highlighting any
#     sentence even when evidence exists on Paper B page 5
# ---------------------------------------------------------------------------
def test_20_page_only_event_opens_doc_b_page_5_without_highlight():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
let theatreHighlightCount = 0;
let overlayPaintCount = 0;
const loadCalls = [];
const meta = { documents: [{ id: 'doc_a', title: 'Paper A' }, { id: 'doc_b', title: 'Paper B' }] };
const corpusSpans = [
  { id: 'ev_a1', document_id: 'doc_a', doc_name: 'Paper A', page_no: 1, quote: 'Page one sentence in Paper A.' },
  { id: 'ev_b5', document_id: 'doc_b', doc_name: 'Paper B', page_no: 5, quote: 'Page five sentence in Paper B.' },
];

const theatre = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const id = preferredDocId || 'doc_a';
    loadCalls.push(id);
    return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' };
  },
  computeExactHighlightRects: () => {
    theatreHighlightCount += 1;
    return {
      ribbons: [{ left: 20, top: 40, width: 140, height: 14 }],
      figureRect: null,
      clusterBounds: { left: 20, top: 40, width: 140, height: 14 },
    };
  },
});

const overlay = mod.createPdfAgentOverlay({
  getPageSlot: () => ({
    pageDiv: makeEl('div'),
    wrapper: fakePageWrap,
    textLayer: makeEl('div'),
    viewport: { width: 480, height: 640 },
    rendered: true,
  }),
  computeExactHighlightRects: () => {
    overlayPaintCount += 1;
    return { ribbons: [{ left: 10, top: 20, width: 100, height: 12 }], figureRect: null, clusterBounds: null };
  },
});

(async () => {
  theatre.setVisible(true);
  theatre.onLiveRunStart({ id: 'run_loc', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  overlay.onLiveRunStart({ id: 'run_loc', status: 'processing' });
  await new Promise(r => setTimeout(r, 30));
  const initialDoc = theatre.getDebugState().mountedDocId;

  // Event A: top-level page: 5 + document_id: 'doc_b' (no evidence_refs, no evidence_ids, no targets)
  const evTop = {
    event_id: 'ev_loc_top',
    sequence: 2,
    role: 'reader',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_b',
    page: 5,
  };
  const runA = {
    id: 'run_loc',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    evidence_spans: corpusSpans,
    live_progress: {
      status: 'processing',
      pages: [5],
      running_tasks: [],
      motion_events: [evTop],
    },
  };
  const normA = mod.normalizeMotionEvents(runA, meta);
  await theatre.onLiveRunUpdate(runA, meta);
  overlay.onLiveRunUpdate(runA, {});
  await new Promise(r => setTimeout(r, 25));

  const dbgA = theatre.getDebugState();
  const sidecarA = mod.pickLiveSidecarTarget(runA, null);
  const hlAfterA = theatreHighlightCount;
  const ovAfterA = overlayPaintCount;

  // Event B: target with only document_id and page: 5 (no evidence_id/unit_id/quote/bbox)
  const evTargetOnly = {
    event_id: 'ev_loc_tgt',
    sequence: 3,
    role: 'reader',
    event_type: 'task_completed',
    status: 'completed',
    task_id: 't_b5',
    attempt: 1,
    targets: [{ document_id: 'doc_b', page: 5 }],
  };
  const runB = {
    id: 'run_loc',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    evidence_spans: corpusSpans,
    live_progress: {
      status: 'processing',
      pages: [5],
      running_tasks: [],
      motion_events: [evTop, evTargetOnly],
    },
  };
  const normB = mod.normalizeMotionEvents(runB, meta);
  await theatre.onLiveRunUpdate(runB, meta);
  overlay.onLiveRunUpdate(runB, {});
  await new Promise(r => setTimeout(r, 25));

  const dbgB = theatre.getDebugState();
  const sidecarB = mod.pickLiveSidecarTarget(runB, null);
  const presForcedFalse = mod.deriveMotionEventPresentation({
    ...normA[0],
    has_direct_evidence: false,
    evidence_refs: [{ document_id: 'doc_b', page: 5 }],
  });

  // Control case: explicit evidence_id DOES resolve direct evidence
  const runCtrl = {
    id: 'run_ctrl',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    evidence_spans: corpusSpans,
    live_progress: {
      status: 'processing',
      motion_events: [
        { event_id: 'ev_ctrl', sequence: 1, role: 'reader', event_type: 'task_completed', status: 'completed', task_id: 't_c', attempt: 1, evidence_ids: ['ev_b5'] },
      ],
    },
  };
  const normCtrl = mod.normalizeMotionEvents(runCtrl, meta);

  console.log(JSON.stringify({
    initialDoc,
    loadCalls,
    normA: normA[0],
    dbgA: { mountedDocId: dbgA.mountedDocId, currentPage: dbgA.currentPage, renderedPages: dbgA.renderedPages, clusterCount: dbgA.renderedClusters.size },
    sidecarA,
    hlAfterA,
    ovAfterA,
    normB1: normB[1],
    dbgB: { mountedDocId: dbgB.mountedDocId, currentPage: dbgB.currentPage, renderedPages: dbgB.renderedPages, clusterCount: dbgB.renderedClusters.size },
    sidecarB,
    hlAfterB: theatreHighlightCount,
    ovAfterB: overlayPaintCount,
    presHasDirectFalse: presForcedFalse.hasDirectEvidence,
    ctrlEv: normCtrl[0],
  }));
  process.exit(0);
})();
"""
    )
    assert data["initialDoc"] == "doc_a"
    assert "doc_b" in data["loadCalls"]

    ev_a = data["normA"]
    assert ev_a["has_direct_evidence"] is False
    assert ev_a["evidence_refs"] == []
    assert ev_a["pages"] == [5]
    assert ev_a["document_id"] == "doc_b"
    assert ev_a["location_ref"] == {"document_id": "doc_b", "doc_name": None, "page": 5}
    assert data["dbgA"]["mountedDocId"] == "doc_b"
    assert data["dbgA"]["currentPage"] == 5
    assert 5 in data["dbgA"]["renderedPages"]
    assert data["dbgA"]["clusterCount"] == 0
    assert data["hlAfterA"] == 0
    assert data["ovAfterA"] == 0
    assert data["sidecarA"] is None

    ev_b = data["normB1"]
    assert ev_b["has_direct_evidence"] is False
    assert ev_b["evidence_refs"] == []
    assert ev_b["pages"] == [5]
    assert ev_b["document_id"] == "doc_b"
    assert ev_b["location_ref"] == {"document_id": "doc_b", "doc_name": None, "page": 5}
    assert data["dbgB"]["mountedDocId"] == "doc_b"
    assert data["dbgB"]["currentPage"] == 5
    assert data["dbgB"]["clusterCount"] == 0
    assert data["hlAfterB"] == 0
    assert data["ovAfterB"] == 0
    assert data["sidecarB"] is None
    assert data["presHasDirectFalse"] is False

    assert data["ctrlEv"]["has_direct_evidence"] is True
    assert data["ctrlEv"]["evidence_refs"][0]["evidence_id"] == "ev_b5"


# ---------------------------------------------------------------------------
# 21. Slow PDF load never overwrites newer navigation (even when newer target
#     is already mounted), and multi-doc single events pick a deterministic
#     primary PDF regardless of load completion order
# ---------------------------------------------------------------------------
def test_21_slow_pdf_load_and_multidoc_event_priority():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_init', title: 'Paper Init' },
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};

function makeHighlightStub(counterObj) {
  return () => {
    counterObj.count += 1;
    return {
      ribbons: [{ left: 16, top: 32, width: 120, height: 14 }],
      figureRect: null,
      clusterBounds: { left: 16, top: 32, width: 120, height: 14 },
    };
  };
}

(async () => {
  // --- 21a: Overlapping unawaited polls (slow doc_b p.5 vs fast already-mounted doc_a p.7) ---
  let resolveSlowB = null;
  const mounts21a = [];
  const hl21a = { count: 0 };
  const theatreA = mod.createAgentTheatre({
    loadPdfForRun: async (_run, _meta, preferredDocId) => {
      const id = preferredDocId || 'doc_a';
      if (id === 'doc_b') {
        return await new Promise((resolve) => {
          resolveSlowB = () => {
            mounts21a.push('doc_b_resolved');
            resolve({ pdfDoc: makeFakePdf('doc_b', 10), docId: 'doc_b', docName: 'Paper B' });
          };
        });
      }
      mounts21a.push(id);
      return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: id === 'doc_a' ? 'Paper A' : id };
    },
    computeExactHighlightRects: makeHighlightStub(hl21a),
  });
  theatreA.setVisible(true);
  theatreA.onLiveRunStart({ id: 'run_21a', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 25));

  const evSlowB5 = {
    event_id: 'ev_21a_b5',
    sequence: 2,
    role: 'reader',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_b',
    page: 5,
  };
  const evFastA7 = {
    event_id: 'ev_21a_a7',
    sequence: 3,
    role: 'reader',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_a',
    page: 7,
  };
  // Poll 1 without await (simulates app.js polling loop calling onLiveRunUpdate without await)
  const pPoll1 = theatreA.onLiveRunUpdate({
    id: 'run_21a',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [evSlowB5] },
  }, meta);
  await new Promise(r => setTimeout(r, 10));
  // Poll 2 arrives before doc_b finishes loading; targets already-mounted doc_a page 7
  const pPoll2 = theatreA.onLiveRunUpdate({
    id: 'run_21a',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [evSlowB5, evFastA7] },
  }, meta);
  await pPoll2;
  const beforeSlowResolve21a = {
    doc: theatreA.getDebugState().mountedDocId,
    page: theatreA.getDebugState().currentPage,
  };
  if (resolveSlowB) resolveSlowB();
  await pPoll1;
  await new Promise(r => setTimeout(r, 15));
  const afterSlowResolve21a = {
    doc: theatreA.getDebugState().mountedDocId,
    page: theatreA.getDebugState().currentPage,
    hlCount: hl21a.count,
  };

  // --- 21b: Slow direct-evidence sweep on doc_b p.5 vs fast already-mounted sweep on doc_a p.7 ---
  let resolveSlowEvB = null;
  const hl21b = { count: 0 };
  const theatreB = mod.createAgentTheatre({
    loadPdfForRun: async (_run, _meta, preferredDocId) => {
      const id = preferredDocId || 'doc_a';
      if (id === 'doc_b') {
        return await new Promise((resolve) => {
          resolveSlowEvB = () => resolve({ pdfDoc: makeFakePdf('doc_b', 10), docId: 'doc_b', docName: 'Paper B' });
        });
      }
      return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: 'Paper A' };
    },
    computeExactHighlightRects: makeHighlightStub(hl21b),
  });
  theatreB.setVisible(true);
  theatreB.onLiveRunStart({ id: 'run_21b', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 25));

  const evSweepSlowB = {
    event_id: 'ev_21b_b5',
    sequence: 2,
    role: 'retrieval',
    event_type: 'node_completed',
    status: 'completed',
    evidence_refs: [{ evidence_id: 'eb5', document_id: 'doc_b', page: 5, quote: 'Slow Paper B quote.' }],
  };
  const evSweepFastA = {
    event_id: 'ev_21b_a7',
    sequence: 3,
    role: 'retrieval',
    event_type: 'node_completed',
    status: 'completed',
    evidence_refs: [{ evidence_id: 'ea7', document_id: 'doc_a', page: 7, quote: 'Fast Paper A quote.' }],
  };
  const pEv1 = theatreB.onLiveRunUpdate({
    id: 'run_21b',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [evSweepSlowB] },
  }, meta);
  await new Promise(r => setTimeout(r, 10));
  const pEv2 = theatreB.onLiveRunUpdate({
    id: 'run_21b',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [evSweepSlowB, evSweepFastA] },
  }, meta);
  await pEv2;
  if (resolveSlowEvB) resolveSlowEvB();
  await pEv1;
  await new Promise(r => setTimeout(r, 15));
  const after21b = {
    doc: theatreB.getDebugState().mountedDocId,
    page: theatreB.getDebugState().currentPage,
    clusterDocs: Array.from(theatreB.getDebugState().renderedClusters.values()).map(c => c.docId),
    clusterPages: Array.from(theatreB.getDebugState().renderedClusters.values()).map(c => c.pageNo),
  };

  // --- 21c: Single event with targets on BOTH doc_a & doc_b, inverting load order ---
  async function runMultiDocCase({ initDoc, delayA, delayB, targets, parallel = true }) {
    const hl = { count: 0 };
    const loadOrder = [];
    const th = mod.createAgentTheatre({
      loadPdfForRun: async (_run, _meta, preferredDocId) => {
        const id = preferredDocId || initDoc;
        const delay = id === 'doc_a' ? delayA : (id === 'doc_b' ? delayB : 0);
        if (delay > 0) await new Promise(r => setTimeout(r, delay));
        loadOrder.push(id);
        const name = id === 'doc_a' ? 'Paper A' : (id === 'doc_b' ? 'Paper B' : 'Paper Init');
        return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: name };
      },
      computeExactHighlightRects: makeHighlightStub(hl),
    });
    th.setVisible(true);
    const runId = 'run_21c_' + initDoc + '_' + delayA + '_' + delayB + '_' + (parallel ? 'par' : 'seq');
    th.onLiveRunStart({ id: runId, status: 'processing', document_ids: [initDoc, 'doc_a', 'doc_b'] }, meta);
    await new Promise(r => setTimeout(r, 25));
    const evMulti = {
      event_id: runId + '_ev',
      sequence: 2,
      role: 'retrieval',
      event_type: 'node_completed',
      status: 'completed',
      dispatched_tasks: parallel
        ? [
            { role: 'retrieval', target_doc: targets[0].document_id },
            { role: 'reader', target_doc: targets[1].document_id },
          ]
        : [],
      evidence_refs: targets,
    };
    await th.onLiveRunUpdate({
      id: runId,
      status: 'processing',
      document_ids: [initDoc, 'doc_a', 'doc_b'],
      live_progress: { status: 'processing', running_tasks: [], motion_events: [evMulti] },
    }, meta);
    await new Promise(r => setTimeout(r, 45));
    const dbg = th.getDebugState();
    return {
      doc: dbg.mountedDocId,
      page: dbg.currentPage,
      clusterDocs: Array.from(dbg.renderedClusters.values()).map(c => c.docId),
      clusterPages: Array.from(dbg.renderedClusters.values()).map(c => c.pageNo),
      loadOrder,
    };
  }

  const abTargets = [
    { evidence_id: 'ev_a2', document_id: 'doc_a', doc_name: 'Paper A', page: 2, quote: 'Alpha evidence on page 2.' },
    { evidence_id: 'ev_b5', document_id: 'doc_b', doc_name: 'Paper B', page: 5, quote: 'Beta evidence on page 5.' },
  ];
  const baTargets = [abTargets[1], abTargets[0]];

  const multiSlowAFastB = await runMultiDocCase({ initDoc: 'doc_init', delayA: 35, delayB: 0, targets: abTargets, parallel: true });
  const multiFastASlowB = await runMultiDocCase({ initDoc: 'doc_init', delayA: 0, delayB: 35, targets: abTargets, parallel: true });
  const multiBMountedSlowA = await runMultiDocCase({ initDoc: 'doc_b', delayA: 35, delayB: 0, targets: abTargets, parallel: true });
  const multiNonParallelSlowA = await runMultiDocCase({ initDoc: 'doc_init', delayA: 35, delayB: 0, targets: abTargets, parallel: false });
  const multiNonParallelFastA = await runMultiDocCase({ initDoc: 'doc_init', delayA: 0, delayB: 35, targets: abTargets, parallel: false });
  const multiAMountedSlowBFirst = await runMultiDocCase({ initDoc: 'doc_a', delayA: 0, delayB: 35, targets: baTargets, parallel: true });

  console.log(JSON.stringify({
    beforeSlowResolve21a,
    afterSlowResolve21a,
    after21b,
    multiSlowAFastB,
    multiFastASlowB,
    multiBMountedSlowA,
    multiNonParallelSlowA,
    multiNonParallelFastA,
    multiAMountedSlowBFirst,
  }));
  process.exit(0);
})();
"""
    )
    assert data["beforeSlowResolve21a"] == {"doc": "doc_a", "page": 7}
    assert data["afterSlowResolve21a"] == {"doc": "doc_a", "page": 7, "hlCount": 0}

    assert data["after21b"]["doc"] == "doc_a"
    assert data["after21b"]["page"] == 7
    assert data["after21b"]["clusterDocs"] == ["doc_a"]
    assert data["after21b"]["clusterPages"] == [7]

    # Deterministic primary doc rule: first target's document ALWAYS wins regardless of load order
    for key in (
        "multiSlowAFastB",
        "multiFastASlowB",
        "multiBMountedSlowA",
        "multiNonParallelSlowA",
        "multiNonParallelFastA",
    ):
        res = data[key]
        assert res["doc"] == "doc_a", f"{key} should end on primary doc_a: {res}"
        assert res["page"] == 2, f"{key} should end on page 2 of doc_a: {res}"
        assert res["clusterDocs"] == ["doc_a"], f"{key} must only highlight doc_a: {res}"
        assert res["clusterPages"] == [2]

    res_ba = data["multiAMountedSlowBFirst"]
    assert res_ba["doc"] == "doc_b"
    assert res_ba["page"] == 5
    assert res_ba["clusterDocs"] == ["doc_b"]
    assert res_ba["clusterPages"] == [5]


# ---------------------------------------------------------------------------
# 22. Live banner & spotlight stay synced with reducer accepted state on both:
#     (a) task_completed(1) -> late task_started(1)
#     (b) task_completed(2) -> late task_timed_out(1) while preserving attempt-1 history
# ---------------------------------------------------------------------------
def test_22_live_banner_synced_with_reducer_accepted_state():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = { documents: [{ id: 'doc_a', title: 'Paper A' }] };
const theatre = mod.createAgentTheatre({
  loadPdfForRun: async () => ({ pdfDoc: makeFakePdf('doc_a', 5), docId: 'doc_a', docName: 'Paper A' }),
});
const overlay = mod.createPdfAgentOverlay({
  getPageSlot: () => ({
    pageDiv: makeEl('div'),
    wrapper: fakePageWrap,
    textLayer: makeEl('div'),
    viewport: { width: 480, height: 640 },
    rendered: true,
  }),
});

(async () => {
  theatre.setVisible(true);

  // --- 22a: task_completed(1) followed by late task_started(1) ---
  const evsA = [
    { event_id: 'a0', sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', attempt: 0 },
    { event_id: 'a1', sequence: 2, task_id: 't_done', role: 'reader', event_type: 'task_started', status: 'running', attempt: 1, round_index: 0 },
    { event_id: 'a2', sequence: 3, task_id: 't_done', role: 'reader', event_type: 'task_completed', status: 'completed', attempt: 1, round_index: 0 },
    { event_id: 'a3', sequence: 4, task_id: 't_done', role: 'reader', event_type: 'task_started', status: 'running', attempt: 1, round_index: 0 },
  ];
  const runA = {
    id: 'run_22a',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: { status: 'processing', running_tasks: [], queued_tasks: [], retrying_tasks: [], motion_events: evsA },
  };
  const hostA = makeEl('div');
  const stageA = mod.createInlineLiveMotionStage(hostA, {});
  theatre.onLiveRunStart({ id: 'run_22a', status: 'processing' }, meta);
  overlay.onLiveRunStart({ id: 'run_22a', status: 'processing' });
  stageA.onLiveRunStart({ id: 'run_22a', status: 'processing' }, meta);
  await new Promise(r => setTimeout(r, 20));

  await theatre.onLiveRunUpdate(runA, meta);
  overlay.onLiveRunUpdate(runA, {});
  stageA.onLiveRunUpdate(runA, meta);

  const dbgA = theatre.getDebugState();
  const res22a = {
    acceptedType: dbgA.liveMotionState?.latestAcceptedEvent?.event_type || null,
    acceptedAttempt: dbgA.liveMotionState?.latestAcceptedEvent?.attempt ?? null,
    activeRoles: dbgA.activeRoles,
    theatreBannerHeadline: dbgA.bannerHeadline,
    theatreBannerHtml: domById.theatreWaitingBanner.innerHTML,
    theatreRibbon: domById.theatreStageStatusText.textContent,
    overlayBarText: domById.pltbActionText.textContent,
    inlineSpotlight: hostA.querySelector('.inline-live-stage').querySelector('.ils-spotlight-title').textContent,
    rowPhase: dbgA.timelineRows.find(r => r.rowKey === 'task:r0:t_done:a1')?.phase || null,
    feedPhase: dbgA.liveFeedItems.find(r => r.rowKey === 'task:r0:t_done:a1')?.phase || null,
  };

  // --- 22b: attempt 2 completed -> late attempt 1 timeout (will_retry=false) ---
  const evsB = [
    { event_id: 'b0', sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', attempt: 0 },
    { event_id: 'b1', sequence: 2, task_id: 't_retry_done', role: 'reader', event_type: 'task_started', status: 'running', attempt: 1, round_index: 0 },
    { event_id: 'b2', sequence: 3, task_id: 't_retry_done', role: 'reader', event_type: 'task_retried', status: 'retrying', attempt: 2, round_index: 0 },
    { event_id: 'b3', sequence: 4, task_id: 't_retry_done', role: 'reader', event_type: 'task_completed', status: 'completed', attempt: 2, round_index: 0 },
    { event_id: 'b4', sequence: 5, task_id: 't_retry_done', role: 'reader', event_type: 'task_timed_out', status: 'timed_out', attempt: 1, will_retry: false, round_index: 0 },
  ];
  const runB = {
    id: 'run_22b',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: { status: 'processing', running_tasks: [], queued_tasks: [], retrying_tasks: [], motion_events: evsB },
  };
  const hostB = makeEl('div');
  const stageB = mod.createInlineLiveMotionStage(hostB, {});
  theatre.onLiveRunStart({ id: 'run_22b', status: 'processing' }, meta);
  overlay.onLiveRunStart({ id: 'run_22b', status: 'processing' });
  stageB.onLiveRunStart({ id: 'run_22b', status: 'processing' }, meta);
  await new Promise(r => setTimeout(r, 20));

  // Feed in 2 polls: first up to attempt 2 completed, then late attempt 1 timeout
  await theatre.onLiveRunUpdate({
    ...runB,
    live_progress: { ...runB.live_progress, motion_events: evsB.slice(0, 4) },
  }, meta);
  await theatre.onLiveRunUpdate(runB, meta);
  overlay.onLiveRunUpdate(runB, {});
  stageB.onLiveRunUpdate(runB, meta);

  const dbgB = theatre.getDebugState();
  const res22b = {
    acceptedType: dbgB.liveMotionState?.latestAcceptedEvent?.event_type || null,
    acceptedAttempt: dbgB.liveMotionState?.latestAcceptedEvent?.attempt ?? null,
    activeRoles: dbgB.activeRoles,
    waitingRetryCount: dbgB.liveMotionState?.waitingRetryTasks?.length ?? -1,
    theatreBannerHeadline: dbgB.bannerHeadline,
    theatreRibbon: domById.theatreStageStatusText.textContent,
    overlayBarText: domById.pltbActionText.textContent,
    inlineSpotlight: hostB.querySelector('.inline-live-stage').querySelector('.ils-spotlight-title').textContent,
    rowA1Phase: dbgB.timelineRows.find(r => r.rowKey === 'task:r0:t_retry_done:a1')?.phase || null,
    rowA2Phase: dbgB.timelineRows.find(r => r.rowKey === 'task:r0:t_retry_done:a2')?.phase || null,
    feedA1Phase: dbgB.liveFeedItems.find(r => r.rowKey === 'task:r0:t_retry_done:a1')?.phase || null,
    feedA2Phase: dbgB.liveFeedItems.find(r => r.rowKey === 'task:r0:t_retry_done:a2')?.phase || null,
  };

  // --- 22c: attempt 2 completed -> late attempt 1 timeout with will_retry=true ---
  const evsC = [
    ...evsB.slice(0, 4),
    { event_id: 'c4', sequence: 5, task_id: 't_retry_done', role: 'reader', event_type: 'task_timed_out', status: 'retrying', attempt: 1, will_retry: true, round_index: 0 },
  ];
  const runC = {
    id: 'run_22c',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: { status: 'processing', running_tasks: [], queued_tasks: [], retrying_tasks: [], motion_events: evsC },
  };
  const msC = mod.reduceLiveMotionState(mod.normalizeMotionEvents(runC, meta), null, 'processing');
  const res22c = {
    acceptedType: msC.latestAcceptedEvent?.event_type || null,
    acceptedAttempt: msC.latestAcceptedEvent?.attempt ?? null,
    waitingRetryCount: msC.waitingRetryTasks.length,
  };

  console.log(JSON.stringify({ res22a, res22b, res22c }));
  process.exit(0);
})();
"""
    )
    a = data["res22a"]
    assert a["acceptedType"] == "task_completed" and a["acceptedAttempt"] == 1
    assert a["activeRoles"] == []
    assert a["rowPhase"] == "completed" and a["feedPhase"] == "completed"
    for label in ("theatreBannerHeadline", "theatreRibbon", "overlayBarText", "inlineSpotlight"):
        assert "Hoàn thành" in a[label], f"22a {label} missing Hoàn thành: {a[label]}"
        assert "Đang chạy" not in a[label], f"22a {label} leaked Đang chạy: {a[label]}"
    assert "Đang chạy" not in a["theatreBannerHtml"]

    b = data["res22b"]
    assert b["acceptedType"] == "task_completed" and b["acceptedAttempt"] == 2
    assert b["activeRoles"] == [] and b["waitingRetryCount"] == 0
    # History rows MUST preserve attempt-1 timeout AND attempt-2 completed
    assert b["rowA1Phase"] == "timed_out" and b["rowA2Phase"] == "completed"
    assert b["feedA1Phase"] == "timed_out" and b["feedA2Phase"] == "completed"
    # Banners MUST stay on attempt-2 completed (NEVER attempt-1 timeout)
    for label in ("theatreBannerHeadline", "theatreRibbon", "overlayBarText", "inlineSpotlight"):
        assert "Lần 2" in b[label] and "Hoàn thành" in b[label], f"22b {label} wrong: {b[label]}"
        assert "Hết thời gian" not in b[label], f"22b {label} leaked attempt-1 timeout: {b[label]}"

    c = data["res22c"]
    assert c["acceptedType"] == "task_completed" and c["acceptedAttempt"] == 2
    assert c["waitingRetryCount"] == 0


# ---------------------------------------------------------------------------
# 23. Fact-Checker location-only event opens target PDF/page without applying
#     stale lp.stats verdict colors to existing highlights; Reader event with
#     only doc_name + page switches to Paper B without highlighting
# ---------------------------------------------------------------------------
def test_23_location_only_fact_checker_and_doc_name_navigation():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};
const corpusSpans = [
  { id: 'ev_a1', document_id: 'doc_a', doc_name: 'Paper A', page_no: 1, quote: 'Paper A baseline metric is 82.4%.' },
  { id: 'ev_b5', document_id: 'doc_b', doc_name: 'Paper B', page_no: 5, quote: 'Paper B page five finding is 95.1%.' },
];

let theatreHlCalls = 0;
let overlayHlCalls = 0;
const loadCalls = [];

const theatre = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const raw = String(preferredDocId || 'doc_a');
    loadCalls.push(raw);
    const isB = raw.toLowerCase() === 'doc_b' || raw.toLowerCase() === 'paper b';
    const id = isB ? 'doc_b' : 'doc_a';
    return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: isB ? 'Paper B' : 'Paper A' };
  },
  computeExactHighlightRects: () => {
    theatreHlCalls += 1;
    return {
      ribbons: [{ left: 20, top: 40, width: 140, height: 14 }],
      figureRect: null,
      clusterBounds: { left: 20, top: 40, width: 140, height: 14 },
    };
  },
});

const overlay = mod.createPdfAgentOverlay({
  getPageSlot: () => ({
    pageDiv: makeEl('div'),
    wrapper: fakePageWrap,
    textLayer: makeEl('div'),
    viewport: { width: 480, height: 640 },
    rendered: true,
  }),
  computeExactHighlightRects: () => {
    overlayHlCalls += 1;
    return {
      ribbons: [{ left: 12, top: 24, width: 110, height: 12 }],
      figureRect: null,
      clusterBounds: { left: 12, top: 24, width: 110, height: 12 },
    };
  },
});

(async () => {
  theatre.setVisible(true);

  // --- 23a & 23b: Seed an unverified highlight on Paper A p.1 + stale lp.stats ---
  theatre.onLiveRunStart({ id: 'run_23fc', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  overlay.onLiveRunStart({ id: 'run_23fc', status: 'processing' });
  await new Promise(r => setTimeout(r, 25));

  const evSeedA1 = {
    event_id: 'ev_seed_a1',
    sequence: 1,
    role: 'retrieval',
    event_type: 'node_completed',
    status: 'completed',
    evidence_refs: [{ evidence_id: 'ev_a1', document_id: 'doc_a', doc_name: 'Paper A', page: 1, quote: 'Paper A baseline metric is 82.4%.' }],
  };
  const runSeed = {
    id: 'run_23fc',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    evidence_spans: corpusSpans,
    live_progress: {
      status: 'processing',
      running_tasks: [],
      stats: { support_count: 2, reject_count: 0 },
      claim_verifications: [{ claim_id: 'c1', verdict: 'SUPPORTED', evidence_ids: ['ev_a1'] }],
      motion_events: [evSeedA1],
    },
  };
  await theatre.onLiveRunUpdate(runSeed, meta);
  overlay.onLiveRunUpdate(runSeed, {});
  await new Promise(r => setTimeout(r, 25));

  const hlAfterSeed = theatreHlCalls;
  const ovAfterSeed = overlayHlCalls;
  const seedCluster = Array.from(theatre.getDebugState().renderedClusters.values())[0] || null;
  const seedRibbonClassesBefore = (seedCluster?.els || [])
    .filter(el => el.classList.contains('theatre-hl-ribbon'))
    .map(el => Array.from(el.classList));

  // 23a: Fact-Checker location-only event on SAME doc (doc_a page 5) while lp.stats has support_count: 2
  const evFcSameDoc = {
    event_id: 'ev_fc_loc_a5',
    sequence: 2,
    role: 'fact_checker',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_a',
    page: 5,
  };
  const runFcSame = {
    ...runSeed,
    live_progress: {
      ...runSeed.live_progress,
      pages: [5],
      motion_events: [evSeedA1, evFcSameDoc],
    },
  };
  await theatre.onLiveRunUpdate(runFcSame, meta);
  overlay.onLiveRunUpdate(runFcSame, {});
  await new Promise(r => setTimeout(r, 25));

  const dbgSame = theatre.getDebugState();
  const clusterAfterSame = Array.from(dbgSame.renderedClusters.values())[0] || null;
  const ribbonClassesAfterSame = (clusterAfterSame?.els || [])
    .filter(el => el.classList.contains('theatre-hl-ribbon'))
    .map(el => Array.from(el.classList));
  const overlayLayerHtmlAfterSame = (fakePageWrap.children || []).map(c => c.className + ':' + (c.children || []).map(x => x.className).join(',')).join('|');
  const res23a = {
    doc: dbgSame.mountedDocId,
    page: dbgSame.currentPage,
    hlDelta: theatreHlCalls - hlAfterSeed,
    ovDelta: overlayHlCalls - ovAfterSeed,
    clusterState: clusterAfterSame?.verificationState || null,
    seedRibbonClassesBefore,
    ribbonClassesAfterSame,
    overlayLayerHtmlAfterSame,
    sidecar: mod.pickLiveSidecarTarget(runFcSame, { eventId: 'ev_seed_a1', sequence: 1 }),
  };

  // 23b: Fact-Checker location-only event switching to doc_b page 5 while lp.stats still has support_count: 2
  const evFcDocB = {
    event_id: 'ev_fc_loc_b5',
    sequence: 3,
    role: 'fact_checker',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_b',
    page: 5,
  };
  const runFcDocB = {
    ...runSeed,
    live_progress: {
      ...runSeed.live_progress,
      pages: [5],
      motion_events: [evSeedA1, evFcSameDoc, evFcDocB],
    },
  };
  const hlBefore23b = theatreHlCalls;
  const ovBefore23b = overlayHlCalls;
  await theatre.onLiveRunUpdate(runFcDocB, meta);
  overlay.onLiveRunUpdate(runFcDocB, {});
  await new Promise(r => setTimeout(r, 25));

  const dbgB = theatre.getDebugState();
  const priorExtStates = Array.from(dbgB.activeExtractions.values()).map(x => x.verificationState);
  const res23b = {
    doc: dbgB.mountedDocId,
    page: dbgB.currentPage,
    renderedPages: dbgB.renderedPages,
    clusterCountOnB: dbgB.renderedClusters.size,
    priorExtStates,
    hlDelta: theatreHlCalls - hlBefore23b,
    ovDelta: overlayHlCalls - ovBefore23b,
    sidecar: mod.pickLiveSidecarTarget(runFcDocB, { eventId: 'ev_seed_a1', sequence: 1 }),
  };

  // --- 23c: Reader event with ONLY doc_name: 'Paper B' + page: 5 (missing document_id) ---
  async function runDocNameOnlyCase(runId, sessionMeta) {
    const hlBefore = theatreHlCalls;
    const ovBefore = overlayHlCalls;
    theatre.onLiveRunStart({ id: runId, status: 'processing', document_ids: ['doc_a', 'doc_b'] }, sessionMeta);
    overlay.onLiveRunStart({ id: runId, status: 'processing' });
    await new Promise(r => setTimeout(r, 25));
    const initDoc = theatre.getDebugState().mountedDocId;
    const evNameOnly = {
      event_id: runId + '_ev_name_b5',
      sequence: 2,
      role: 'reader',
      event_type: 'node_completed',
      status: 'completed',
      doc_name: 'Paper B',
      page: 5,
    };
    const runObj = {
      id: runId,
      status: 'processing',
      document_ids: ['doc_a', 'doc_b'],
      evidence_spans: corpusSpans,
      live_progress: { status: 'processing', running_tasks: [], pages: [5], motion_events: [evNameOnly] },
    };
    await theatre.onLiveRunUpdate(runObj, sessionMeta);
    overlay.onLiveRunUpdate(runObj, {});
    await new Promise(r => setTimeout(r, 25));
    const dbg = theatre.getDebugState();
    return {
      initDoc,
      doc: dbg.mountedDocId,
      docName: dbg.mountedDocName,
      page: dbg.currentPage,
      clusterCount: dbg.renderedClusters.size,
      hlDelta: theatreHlCalls - hlBefore,
      ovDelta: overlayHlCalls - ovBefore,
      sidecar: mod.pickLiveSidecarTarget(runObj, null),
    };
  }

  const res23cWithMeta = await runDocNameOnlyCase('run_23c_meta', meta);
  const res23cNoMeta = await runDocNameOnlyCase('run_23c_nometa', {});

  console.log(JSON.stringify({ res23a, res23b, res23cWithMeta, res23cNoMeta, loadCalls }));
  process.exit(0);
})();
"""
    )
    a = data["res23a"]
    assert a["doc"] == "doc_a" and a["page"] == 5
    assert a["hlDelta"] == 0 and a["ovDelta"] == 0
    assert a["sidecar"] is None
    assert a["clusterState"] == "retrieved"
    for cls_list in a["ribbonClassesAfterSame"]:
        assert "is-verified" not in cls_list and "state-verified" not in cls_list
        assert "is-rejected" not in cls_list and "state-rejected" not in cls_list
    assert "is-verified" not in a["overlayLayerHtmlAfterSame"]
    assert "is-rejected" not in a["overlayLayerHtmlAfterSame"]

    b = data["res23b"]
    assert b["doc"] == "doc_b" and b["page"] == 5
    assert 5 in b["renderedPages"]
    assert b["clusterCountOnB"] == 0
    assert b["hlDelta"] == 0 and b["ovDelta"] == 0
    assert b["sidecar"] is None
    assert b["priorExtStates"] == ["retrieved"]

    for key in ("res23cWithMeta", "res23cNoMeta"):
        c = data[key]
        assert c["initDoc"] == "doc_a", f"{key} must start on doc_a: {c}"
        assert c["doc"] == "doc_b" and c["docName"] == "Paper B", f"{key} must switch to Paper B: {c}"
        assert c["page"] == 5
        assert c["clusterCount"] == 0
        assert c["hlDelta"] == 0 and c["ovDelta"] == 0
        assert c["sidecar"] is None


# ---------------------------------------------------------------------------
# 24. Duplicate-named PDFs match strictly by ID when both IDs are valid, and
#     only fall back to document name when an ID is missing
# ---------------------------------------------------------------------------
def test_24_duplicate_doc_names_match_by_id_and_fallback_to_name():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const dupMeta = {
  documents: [
    { id: 'doc_a', title: 'Results' },
    { id: 'doc_b', title: 'Results' },
  ],
};
const partialMeta = {
  documents: [
    { id: 'doc_a', title: 'Results' },
  ],
};
const distinctMeta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};

function makeTheatre(nameMap) {
  const loadCalls = [];
  let hlCount = 0;
  const theatre = mod.createAgentTheatre({
    loadPdfForRun: async (_run, _meta, preferredDocId) => {
      const raw = String(preferredDocId || 'doc_a');
      loadCalls.push(raw);
      const low = raw.toLowerCase();
      const id = (low === 'doc_b' || low === 'paper b') ? 'doc_b' : 'doc_a';
      return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: nameMap[id] || 'Results' };
    },
    computeExactHighlightRects: () => {
      hlCount += 1;
      return {
        ribbons: [{ left: 20, top: 40, width: 130, height: 14 }],
        figureRect: null,
        clusterBounds: { left: 20, top: 40, width: 130, height: 14 },
      };
    },
  });
  return { theatre, loadCalls, getHlCount: () => hlCount };
}

(async () => {
  // 24a: Location-only event for doc_b page 5 when both doc_a and doc_b are named "Results"
  const caseA = makeTheatre({ doc_a: 'Results', doc_b: 'Results' });
  caseA.theatre.setVisible(true);
  caseA.theatre.onLiveRunStart({ id: 'run_24a', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, dupMeta);
  await new Promise(r => setTimeout(r, 25));
  const initDocA = caseA.theatre.getDebugState().mountedDocId;
  await caseA.theatre.onLiveRunUpdate({
    id: 'run_24a',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      pages: [5],
      motion_events: [
        {
          event_id: 'ev_24a_b5',
          sequence: 2,
          role: 'reader',
          event_type: 'node_completed',
          status: 'completed',
          document_id: 'doc_b',
          doc_name: 'Results',
          page: 5,
        },
      ],
    },
  }, dupMeta);
  const dbgA = caseA.theatre.getDebugState();

  // 24b: Direct-evidence sweep for doc_b page 5 when both PDFs are named "Results"
  const caseB = makeTheatre({ doc_a: 'Results', doc_b: 'Results' });
  caseB.theatre.setVisible(true);
  caseB.theatre.onLiveRunStart({ id: 'run_24b', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, dupMeta);
  await new Promise(r => setTimeout(r, 25));
  await caseB.theatre.onLiveRunUpdate({
    id: 'run_24b',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      motion_events: [
        {
          event_id: 'ev_24b_b5',
          sequence: 2,
          role: 'retrieval',
          event_type: 'node_completed',
          status: 'completed',
          evidence_refs: [
            { evidence_id: 'eb5', document_id: 'doc_b', doc_name: 'Results', page: 5, quote: 'Doc B Results page 5.' },
          ],
        },
      ],
    },
  }, dupMeta);
  const dbgB = caseB.theatre.getDebugState();

  // 24c: Single multi-doc event with both doc_a and doc_b named "Results" -> only primary doc_a is highlighted
  const caseC = makeTheatre({ doc_a: 'Results', doc_b: 'Results' });
  caseC.theatre.setVisible(true);
  caseC.theatre.onLiveRunStart({ id: 'run_24c', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, dupMeta);
  await new Promise(r => setTimeout(r, 25));
  await caseC.theatre.onLiveRunUpdate({
    id: 'run_24c',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      motion_events: [
        {
          event_id: 'ev_24c_multi',
          sequence: 2,
          role: 'retrieval',
          event_type: 'node_completed',
          status: 'completed',
          dispatched_tasks: [
            { role: 'retrieval', target_doc: 'doc_a' },
            { role: 'reader', target_doc: 'doc_b' },
          ],
          evidence_refs: [
            { evidence_id: 'ea2', document_id: 'doc_a', doc_name: 'Results', page: 2, quote: 'Doc A Results page 2.' },
            { evidence_id: 'eb5', document_id: 'doc_b', doc_name: 'Results', page: 5, quote: 'Doc B Results page 5.' },
          ],
        },
      ],
    },
  }, dupMeta);
  const dbgC = caseC.theatre.getDebugState();

  // 24d: Explicit doc_b ID missing from sessionMeta must NOT resolve to doc_a via shared name "Results"
  const caseD = makeTheatre({ doc_a: 'Results', doc_b: 'Results' });
  caseD.theatre.setVisible(true);
  caseD.theatre.onLiveRunStart({ id: 'run_24d', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, partialMeta);
  await new Promise(r => setTimeout(r, 25));
  await caseD.theatre.onLiveRunUpdate({
    id: 'run_24d',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      pages: [5],
      motion_events: [
        {
          event_id: 'ev_24d_b5',
          sequence: 2,
          role: 'reader',
          event_type: 'node_completed',
          status: 'completed',
          document_id: 'doc_b',
          doc_name: 'Results',
          page: 5,
        },
      ],
    },
  }, partialMeta);
  const dbgD = caseD.theatre.getDebugState();

  // 24e: Control — missing ID still falls back to doc_name
  const caseE = makeTheatre({ doc_a: 'Paper A', doc_b: 'Paper B' });
  caseE.theatre.setVisible(true);
  caseE.theatre.onLiveRunStart({ id: 'run_24e', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, distinctMeta);
  await new Promise(r => setTimeout(r, 25));
  await caseE.theatre.onLiveRunUpdate({
    id: 'run_24e',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      pages: [4],
      motion_events: [
        {
          event_id: 'ev_24e_name',
          sequence: 2,
          role: 'reader',
          event_type: 'node_completed',
          status: 'completed',
          doc_name: 'Paper B',
          page: 4,
        },
      ],
    },
  }, distinctMeta);
  const dbgE = caseE.theatre.getDebugState();

  console.log(JSON.stringify({
    res24a: {
      initDoc: initDocA,
      doc: dbgA.mountedDocId,
      page: dbgA.currentPage,
      renderedPages: dbgA.renderedPages,
      loadCalls: caseA.loadCalls,
      hlCount: caseA.getHlCount(),
    },
    res24b: {
      doc: dbgB.mountedDocId,
      page: dbgB.currentPage,
      clusterDocs: Array.from(dbgB.renderedClusters.values()).map(c => c.docId),
      clusterPages: Array.from(dbgB.renderedClusters.values()).map(c => c.pageNo),
    },
    res24c: {
      doc: dbgC.mountedDocId,
      page: dbgC.currentPage,
      clusterDocs: Array.from(dbgC.renderedClusters.values()).map(c => c.docId),
      clusterPages: Array.from(dbgC.renderedClusters.values()).map(c => c.pageNo),
    },
    res24d: {
      doc: dbgD.mountedDocId,
      page: dbgD.currentPage,
      loadCalls: caseD.loadCalls,
    },
    res24e: {
      doc: dbgE.mountedDocId,
      page: dbgE.currentPage,
    },
  }));
  process.exit(0);
})();
"""
    )
    a = data["res24a"]
    assert a["initDoc"] == "doc_a"
    assert a["doc"] == "doc_b" and a["page"] == 5
    assert 5 in a["renderedPages"]
    assert "doc_b" in a["loadCalls"]
    assert a["hlCount"] == 0

    b = data["res24b"]
    assert b["doc"] == "doc_b" and b["page"] == 5
    assert b["clusterDocs"] == ["doc_b"]
    assert b["clusterPages"] == [5]

    c = data["res24c"]
    assert c["doc"] == "doc_a" and c["page"] == 2
    assert c["clusterDocs"] == ["doc_a"]
    assert c["clusterPages"] == [2]

    d = data["res24d"]
    assert d["doc"] == "doc_b" and d["page"] == 5
    assert "doc_b" in d["loadCalls"]

    e = data["res24e"]
    assert e["doc"] == "doc_b" and e["page"] == 4


# ---------------------------------------------------------------------------
# 25. Page switch arriving while PDF B is still awaiting getPage(1) is never
#     dropped, and switching back to already-mounted PDF A cancels B cleanly
# ---------------------------------------------------------------------------
def test_25_page_navigation_preserved_while_pdf_building_first_page():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};

function makeDeferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}

function makeGatedPdf(docId, numPages, page1Gate) {
  let page1Calls = 0;
  return {
    _docId: docId,
    numPages,
    getPage1Calls: () => page1Calls,
    async getPage(pageNo) {
      if (pageNo === 1) {
        page1Calls += 1;
        await page1Gate.promise;
      }
      return {
        getViewport: ({ scale }) => ({ width: 480 * scale, height: 640 * scale, scale }),
        render: () => ({ promise: Promise.resolve() }),
        getTextContent: async () => ({ items: [] }),
      };
    },
  };
}

function makeHighlightStub(counterObj) {
  return () => {
    counterObj.count += 1;
    return {
      ribbons: [{ left: 16, top: 32, width: 120, height: 14 }],
      figureRect: null,
      clusterBounds: { left: 16, top: 32, width: 120, height: 14 },
    };
  };
}

(async () => {
  // --- 25a: Location-only event requesting B page 7 while B awaits getPage(1) ---
  const gate25a = makeDeferred();
  const pdfB25a = makeGatedPdf('doc_b', 10, gate25a);
  const hl25a = { count: 0 };
  const thA = mod.createAgentTheatre({
    loadPdfForRun: async (_run, _meta, preferredDocId) => {
      const id = preferredDocId || 'doc_a';
      if (id === 'doc_b') return { pdfDoc: pdfB25a, docId: 'doc_b', docName: 'Paper B' };
      return { pdfDoc: makeFakePdf('doc_a', 10), docId: 'doc_a', docName: 'Paper A' };
    },
    computeExactHighlightRects: makeHighlightStub(hl25a),
  });
  thA.setVisible(true);
  thA.onLiveRunStart({ id: 'run_25a', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 20));

  const ev25a1 = {
    event_id: 'ev_25a_b5',
    sequence: 2,
    role: 'reader',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_b',
    page: 5,
  };
  const ev25a2 = {
    event_id: 'ev_25a_b7',
    sequence: 3,
    role: 'reader',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_b',
    page: 7,
  };
  const p25a1 = thA.onLiveRunUpdate({
    id: 'run_25a',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [ev25a1] },
  }, meta);
  await new Promise(r => setTimeout(r, 15));
  const mid25a = {
    doc: thA.getDebugState().mountedDocId,
    page: thA.getDebugState().currentPage,
    page1Calls: pdfB25a.getPage1Calls(),
  };

  const p25a2 = thA.onLiveRunUpdate({
    id: 'run_25a',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [ev25a1, ev25a2] },
  }, meta);
  await new Promise(r => setTimeout(r, 15));
  gate25a.resolve();
  await Promise.all([p25a1, p25a2]);
  // Re-polling the same batch afterwards must remain cleanly on B page 7
  await thA.onLiveRunUpdate({
    id: 'run_25a',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [ev25a1, ev25a2] },
  }, meta);
  const dbg25a = thA.getDebugState();

  // --- 25b: Direct-evidence event requesting B page 7 while B awaits getPage(1) ---
  const gate25b = makeDeferred();
  const pdfB25b = makeGatedPdf('doc_b', 10, gate25b);
  const hl25b = { count: 0 };
  const thB = mod.createAgentTheatre({
    loadPdfForRun: async (_run, _meta, preferredDocId) => {
      const id = preferredDocId || 'doc_a';
      if (id === 'doc_b') return { pdfDoc: pdfB25b, docId: 'doc_b', docName: 'Paper B' };
      return { pdfDoc: makeFakePdf('doc_a', 10), docId: 'doc_a', docName: 'Paper A' };
    },
    computeExactHighlightRects: makeHighlightStub(hl25b),
  });
  thB.setVisible(true);
  thB.onLiveRunStart({ id: 'run_25b', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 20));

  const ev25b1 = {
    event_id: 'ev_25b_b5',
    sequence: 2,
    role: 'retrieval',
    event_type: 'node_completed',
    status: 'completed',
    evidence_refs: [{ evidence_id: 'eb5', document_id: 'doc_b', page: 5, quote: 'Page 5 quote' }],
  };
  const ev25b2 = {
    event_id: 'ev_25b_b7',
    sequence: 3,
    role: 'retrieval',
    event_type: 'node_completed',
    status: 'completed',
    evidence_refs: [{ evidence_id: 'eb7', document_id: 'doc_b', page: 7, quote: 'Page 7 quote' }],
  };
  const p25b1 = thB.onLiveRunUpdate({
    id: 'run_25b',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [ev25b1] },
  }, meta);
  await new Promise(r => setTimeout(r, 15));
  const p25b2 = thB.onLiveRunUpdate({
    id: 'run_25b',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [ev25b1, ev25b2] },
  }, meta);
  await new Promise(r => setTimeout(r, 15));
  gate25b.resolve();
  await Promise.all([p25b1, p25b2]);
  const dbg25b = thB.getDebugState();

  // --- 25c: Switching back to already-mounted doc_a page 4 while doc_b awaits getPage(1) ---
  const gate25c = makeDeferred();
  const pdfB25c = makeGatedPdf('doc_b', 10, gate25c);
  const thC = mod.createAgentTheatre({
    loadPdfForRun: async (_run, _meta, preferredDocId) => {
      const id = preferredDocId || 'doc_a';
      if (id === 'doc_b') return { pdfDoc: pdfB25c, docId: 'doc_b', docName: 'Paper B' };
      return { pdfDoc: makeFakePdf('doc_a', 10), docId: 'doc_a', docName: 'Paper A' };
    },
  });
  thC.setVisible(true);
  thC.onLiveRunStart({ id: 'run_25c', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 20));

  const ev25c1 = {
    event_id: 'ev_25c_b5',
    sequence: 2,
    role: 'reader',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_b',
    page: 5,
  };
  const ev25c2 = {
    event_id: 'ev_25c_a4',
    sequence: 3,
    role: 'reader',
    event_type: 'node_completed',
    status: 'completed',
    document_id: 'doc_a',
    page: 4,
  };
  const p25c1 = thC.onLiveRunUpdate({
    id: 'run_25c',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [ev25c1] },
  }, meta);
  await new Promise(r => setTimeout(r, 15));
  await thC.onLiveRunUpdate({
    id: 'run_25c',
    status: 'processing',
    document_ids: ['doc_a', 'doc_b'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [ev25c1, ev25c2] },
  }, meta);
  const beforeResolve25c = {
    doc: thC.getDebugState().mountedDocId,
    page: thC.getDebugState().currentPage,
  };
  gate25c.resolve();
  await p25c1;
  const afterResolve25c = {
    doc: thC.getDebugState().mountedDocId,
    page: thC.getDebugState().currentPage,
  };

  // --- 25d: Initial run PDF mount of doc_b awaiting getPage(1) + event asking for doc_b page 7 ---
  const gate25d = makeDeferred();
  const pdfB25d = makeGatedPdf('doc_b', 10, gate25d);
  const thD = mod.createAgentTheatre({
    loadPdfForRun: async () => ({ pdfDoc: pdfB25d, docId: 'doc_b', docName: 'Paper B' }),
  });
  thD.setVisible(true);
  thD.onLiveRunStart({ id: 'run_25d', status: 'processing', document_ids: ['doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 15));
  const p25d = thD.onLiveRunUpdate({
    id: 'run_25d',
    status: 'processing',
    document_ids: ['doc_b'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      motion_events: [
        {
          event_id: 'ev_25d_b7',
          sequence: 2,
          role: 'reader',
          event_type: 'node_completed',
          status: 'completed',
          document_id: 'doc_b',
          page: 7,
        },
      ],
    },
  }, meta);
  await new Promise(r => setTimeout(r, 15));
  gate25d.resolve();
  await p25d;
  const dbg25d = thD.getDebugState();

  console.log(JSON.stringify({
    mid25a,
    res25a: {
      doc: dbg25a.mountedDocId,
      page: dbg25a.currentPage,
      renderedPages: dbg25a.renderedPages,
      hlCount: hl25a.count,
      page1Calls: pdfB25a.getPage1Calls(),
    },
    res25b: {
      doc: dbg25b.mountedDocId,
      page: dbg25b.currentPage,
      clusterDocs: Array.from(dbg25b.renderedClusters.values()).map(c => c.docId),
      clusterPages: Array.from(dbg25b.renderedClusters.values()).map(c => c.pageNo),
    },
    beforeResolve25c,
    afterResolve25c,
    res25d: {
      doc: dbg25d.mountedDocId,
      page: dbg25d.currentPage,
      renderedPages: dbg25d.renderedPages,
    },
  }));
  process.exit(0);
})();
"""
    )
    assert data["mid25a"]["doc"] == "doc_a"
    assert data["mid25a"]["page1Calls"] == 1

    a = data["res25a"]
    assert a["doc"] == "doc_b" and a["page"] == 7
    assert 7 in a["renderedPages"]
    assert a["hlCount"] == 0
    assert a["page1Calls"] == 1

    b = data["res25b"]
    assert b["doc"] == "doc_b" and b["page"] == 7
    assert b["clusterDocs"] == ["doc_b"]
    assert b["clusterPages"] == [7]

    assert data["beforeResolve25c"] == {"doc": "doc_a", "page": 4}
    assert data["afterResolve25c"] == {"doc": "doc_a", "page": 4}

    d = data["res25d"]
    assert d["doc"] == "doc_b" and d["page"] == 7
    assert 7 in d["renderedPages"]


# ---------------------------------------------------------------------------
# 26. Parallel replay shares a single navigation token across same-PDF branches
#     so ALL parallel highlights survive (both trace-driven & legacy replay)
# ---------------------------------------------------------------------------
def test_26_parallel_replay_preserves_all_same_pdf_highlights():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Results' },
    { id: 'doc_b', title: 'Results' },
  ],
};

function makeReplayTheatre() {
  let hlCount = 0;
  const theatre = mod.createAgentTheatre({
    loadPdfForRun: async (_run, _meta, preferredDocId) => {
      const id = preferredDocId || 'doc_a';
      return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: 'Results' };
    },
    computeExactHighlightRects: ({ pageNo }) => {
      hlCount += 1;
      return {
        ribbons: [{ left: 20, top: 30 + pageNo * 10, width: 120, height: 14 }],
        figureRect: null,
        clusterBounds: { left: 20, top: 30 + pageNo * 10, width: 120, height: 14 },
      };
    },
  });
  return { theatre, getHlCount: () => hlCount };
}

(async () => {
  // --- 26a: Trace-driven parallel phase with 2 branches on pages 2 and 3 of the SAME PDF ---
  const caseA = makeReplayTheatre();
  caseA.theatre.setVisible(true);
  caseA.theatre.openRun({
    id: 'run_26a_parallel',
    status: 'completed',
    document_ids: ['doc_a'],
    reasoning_trace: [
      {
        agent: 'supervisor',
        action: 'parallel_dispatch',
        live_pdf_snapshot: {
          role: 'supervisor',
          active_roles: ['retrieval', 'reader'],
          dispatched_tasks: [
            { role: 'retrieval', target_doc: 'doc_a' },
            { role: 'reader', target_doc: 'doc_a' },
          ],
          pages: [2, 3],
          targets: [
            { evidence_id: 'ea2', document_id: 'doc_a', doc_name: 'Results', page: 2, quote: 'Branch 1 finding on page 2.' },
            { evidence_id: 'ea3', document_id: 'doc_a', doc_name: 'Results', page: 3, quote: 'Branch 2 finding on page 3.' },
          ],
        },
      },
    ],
  }, meta);
  await new Promise(r => setTimeout(r, 120));
  const dbgA = caseA.theatre.getDebugState();

  // --- 26b: Trace-driven parallel phase with 2 branches on DIFFERENT PDFs sharing title "Results" ---
  const caseB = makeReplayTheatre();
  caseB.theatre.setVisible(true);
  caseB.theatre.openRun({
    id: 'run_26b_multidoc',
    status: 'completed',
    document_ids: ['doc_a', 'doc_b'],
    reasoning_trace: [
      {
        agent: 'supervisor',
        action: 'parallel_dispatch',
        live_pdf_snapshot: {
          role: 'supervisor',
          active_roles: ['retrieval', 'reader'],
          dispatched_tasks: [
            { role: 'retrieval', target_doc: 'doc_a' },
            { role: 'reader', target_doc: 'doc_b' },
          ],
          pages: [2, 5],
          targets: [
            { evidence_id: 'ea2', document_id: 'doc_a', doc_name: 'Results', page: 2, quote: 'Doc A page 2.' },
            { evidence_id: 'eb5', document_id: 'doc_b', doc_name: 'Results', page: 5, quote: 'Doc B page 5.' },
          ],
        },
      },
    ],
  }, meta);
  await new Promise(r => setTimeout(r, 120));
  const dbgB = caseB.theatre.getDebugState();

  // --- 26c: Legacy fallback replay (no live_pdf_snapshot) with overlapping page 2 & page 3 ---
  const caseC = makeReplayTheatre();
  caseC.theatre.setVisible(true);
  caseC.theatre.openRun({
    id: 'run_26c_legacy',
    status: 'completed',
    document_ids: ['doc_a'],
    reasoning_trace: [],
    evidence_spans: [
      { id: 'ev_l2', document_id: 'doc_a', doc_name: 'Results', page_no: 2, quote: 'Legacy primary page 2.' },
      { id: 'ev_l3', document_id: 'doc_a', doc_name: 'Results', page_no: 3, quote: 'Legacy secondary page 3.' },
    ],
  }, meta);
  await new Promise(r => setTimeout(r, 1450));
  const dbgC = caseC.theatre.getDebugState();

  console.log(JSON.stringify({
    res26a: {
      doc: dbgA.mountedDocId,
      clusterKeys: Array.from(dbgA.renderedClusters.keys()),
      clusterDocs: Array.from(dbgA.renderedClusters.values()).map(c => c.docId),
      clusterPages: Array.from(dbgA.renderedClusters.values()).map(c => c.pageNo).sort((a, b) => a - b),
      hlCount: caseA.getHlCount(),
    },
    res26b: {
      doc: dbgB.mountedDocId,
      clusterDocs: Array.from(dbgB.renderedClusters.values()).map(c => c.docId),
      clusterPages: Array.from(dbgB.renderedClusters.values()).map(c => c.pageNo).sort((a, b) => a - b),
    },
    res26c: {
      doc: dbgC.mountedDocId,
      clusterKeys: Array.from(dbgC.renderedClusters.keys()).sort(),
      clusterPages: Array.from(dbgC.renderedClusters.values()).map(c => c.pageNo).sort((a, b) => a - b),
    },
  }));
  process.exit(0);
})();
"""
    )
    a = data["res26a"]
    assert a["doc"] == "doc_a"
    assert a["clusterDocs"] == ["doc_a", "doc_a"]
    assert a["clusterPages"] == [2, 3], f"Expected both page 2 and 3 highlighted in parallel replay: {a}"
    assert a["hlCount"] == 2

    b = data["res26b"]
    assert b["doc"] == "doc_a"
    assert b["clusterDocs"] == ["doc_a"]
    assert b["clusterPages"] == [2]

    c = data["res26c"]
    assert c["doc"] == "doc_a"
    assert "primary" in c["clusterKeys"] and "secondary" in c["clusterKeys"]
    assert c["clusterPages"] == [2, 3]


# ---------------------------------------------------------------------------
# 27. Supervisor Hub banner on run_started-only (no TypeError) &
#     Scout (A0) separated from Retrieval (A1) in Theatre stage pills
# ---------------------------------------------------------------------------
def test_27_supervisor_run_started_and_scout_stage_separation():
    index_html = INDEX_HTML.read_text(encoding="utf-8")
    pills_start = index_html.index('id="theatreStagePills"')
    pills_block = index_html[pills_start:index_html.index("</div>", pills_start) + 6]
    assert "Agent 0–1" not in pills_block and "Agent 0-1" not in pills_block
    assert 'data-stage-role="supervisor"' in pills_block
    assert 'data-stage-role="scout"' in pills_block and "Tìm nguồn" in pills_block
    assert 'data-stage-role="retrieval"' in pills_block and "Truy hồi" in pills_block

    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const pillSpecs = [
  ['0', 'supervisor', 'Hub • Điều phối'],
  ['1', 'scout', 'A0 • Tìm nguồn'],
  ['2', 'retrieval', 'A1 • Truy hồi'],
  ['3', 'reader', 'A2 • Đọc PDF'],
  ['4', 'summarizer', 'A3 • Tổng hợp'],
  ['5', 'fact_checker', 'A4 • Kiểm chứng'],
  ['6', 'writer', 'A5 • Biên soạn'],
];
const pillsWrap = makeEl('div');
const pillEls = pillSpecs.map(([idx, role, txt]) => {
  const p = makeEl('span');
  p.dataset.stageIdx = idx;
  p.dataset.stageRole = role;
  p.textContent = txt;
  return p;
});
pillsWrap.querySelectorAll = (sel) => (sel === '.theatre-stage-pill' ? pillEls : []);
domById.theatreStagePills = pillsWrap;

const meta = { documents: [{ id: 'doc_a', title: 'Paper A' }] };
const theatre = mod.createAgentTheatre({
  loadPdfForRun: async () => ({ pdfDoc: makeFakePdf('doc_a', 6), docId: 'doc_a', docName: 'Paper A' }),
});

(async () => {
  theatre.setVisible(true);
  theatre.onLiveRunStart({ id: 'run_sup', status: 'processing', document_ids: ['doc_a'] }, meta);
  await new Promise(r => setTimeout(r, 20));

  // Poll with ONLY run_started (role: supervisor) — previously threw TypeError on THEATRE_CURSORS["supervisor"].label
  await theatre.onLiveRunUpdate({
    id: 'run_sup',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      motion_events: [
        {
          event_id: 'ev_run_start',
          sequence: 1,
          role: 'supervisor',
          event_type: 'run_started',
          status: 'running',
        },
      ],
    },
  }, meta);
  const afterRunStart = {
    headline: theatre.getDebugState().bannerHeadline,
    bannerHtml: domById.theatreWaitingBanner.innerHTML,
    stageIdx: theatre.getDebugState().stageIdx,
    activePillRoles: pillEls.filter(p => p.classList.contains('is-active')).map(p => p.dataset.stageRole),
    waitingRole: theatre.getDebugState().liveWaitingRole,
  };

  // Next: Scout (A0) task_started -> activates stageIdx 1 (scout), distinct from retrieval (2)
  await theatre.onLiveRunUpdate({
    id: 'run_sup',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: {
      status: 'processing',
      running_tasks: [{ task_id: 't_scout', role: 'scout', status: 'running', attempt: 1 }],
      motion_events: [
        { event_id: 'ev_run_start', sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running' },
        { event_id: 'ev_scout_start', sequence: 2, role: 'scout', task_id: 't_scout', attempt: 1, event_type: 'task_started', status: 'running' },
      ],
    },
  }, meta);
  const afterScout = {
    headline: theatre.getDebugState().bannerHeadline,
    stageIdx: theatre.getDebugState().stageIdx,
    activePillRoles: pillEls.filter(p => p.classList.contains('is-active')).map(p => p.dataset.stageRole),
  };

  // Next: Retrieval (A1) task_started -> activates stageIdx 2 (retrieval)
  await theatre.onLiveRunUpdate({
    id: 'run_sup',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: {
      status: 'processing',
      running_tasks: [{ task_id: 't_ret', role: 'retrieval', status: 'running', attempt: 1 }],
      motion_events: [
        { event_id: 'ev_run_start', sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running' },
        { event_id: 'ev_scout_start', sequence: 2, role: 'scout', task_id: 't_scout', attempt: 1, event_type: 'task_started', status: 'running' },
        { event_id: 'ev_scout_done', sequence: 3, role: 'scout', task_id: 't_scout', attempt: 1, event_type: 'task_completed', status: 'completed' },
        { event_id: 'ev_ret_start', sequence: 4, role: 'retrieval', task_id: 't_ret', attempt: 1, event_type: 'task_started', status: 'running' },
      ],
    },
  }, meta);
  const afterRetrieval = {
    stageIdx: theatre.getDebugState().stageIdx,
    activePillRoles: pillEls.filter(p => p.classList.contains('is-active')).map(p => p.dataset.stageRole),
  };

  const stageScoutFallback = mod.resolveLiveStageIndex({
    status: 'processing',
    reasoning_trace: [{ agent: 'scout', action: 'search_sources' }],
  });
  const stageRetFallback = mod.resolveLiveStageIndex({
    status: 'processing',
    reasoning_trace: [{ agent: 'retrieval', action: 'hybrid_retrieval' }],
  });

  console.log(JSON.stringify({
    afterRunStart,
    afterScout,
    afterRetrieval,
    stageScoutFallback,
    stageRetFallback,
  }));
  process.exit(0);
})();
"""
    )
    rs = data["afterRunStart"]
    assert "Đang điều phối" in rs["headline"]
    assert "Supervisor Hub" in rs["headline"]
    assert "Đang điều phối" in rs["bannerHtml"]
    assert rs["stageIdx"] == 0
    assert rs["activePillRoles"] == ["supervisor"]
    assert rs["waitingRole"] is None

    assert data["afterScout"]["stageIdx"] == 1
    assert data["afterScout"]["activePillRoles"] == ["scout"]
    assert data["afterRetrieval"]["stageIdx"] == 2
    assert data["afterRetrieval"]["activePillRoles"] == ["retrieval"]

    assert data["stageScoutFallback"]["role"] == "scout"
    assert "Scout" in data["stageScoutFallback"]["text"] and "nguồn" in data["stageScoutFallback"]["text"]
    assert data["stageRetFallback"]["role"] == "retrieval"
    assert "Retrieval" in data["stageRetFallback"]["text"] or "truy hồi" in data["stageRetFallback"]["text"].lower()


# ---------------------------------------------------------------------------
# 28. Single Retrieval event with multi-page evidence keeps ALL passages on A1
#     (never mislabels page 7 as A2 Reader), while explicit parallel dispatch
#     assigns A1 + A2 accurately
# ---------------------------------------------------------------------------
def test_28_retrieval_multipage_cursor_ownership_and_explicit_parallel_reader():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = { documents: [{ id: 'doc_a', title: 'Paper A' }] };
const makeTheatre = () => mod.createAgentTheatre({
  loadPdfForRun: async () => ({ pdfDoc: makeFakePdf('doc_a', 10), docId: 'doc_a', docName: 'Paper A' }),
  computeExactHighlightRects: ({ pageNo }) => ({
    ribbons: [{ left: 20, top: 30 + pageNo * 8, width: 120, height: 14 }],
    figureRect: null,
    clusterBounds: { left: 20, top: 30 + pageNo * 8, width: 120, height: 14 },
  }),
});

(async () => {
  // --- 28a: Single retrieval event with evidence on page 2 and page 7 (Reader never ran) ---
  const thA = makeTheatre();
  thA.setVisible(true);
  thA.onLiveRunStart({ id: 'run_28a', status: 'processing', document_ids: ['doc_a'] }, meta);
  await new Promise(r => setTimeout(r, 20));
  await thA.onLiveRunUpdate({
    id: 'run_28a',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      motion_events: [
        {
          event_id: 'ev_ret_2_7',
          sequence: 2,
          role: 'retrieval',
          event_type: 'node_completed',
          status: 'completed',
          pages: [2, 7],
          targets: [
            { evidence_id: 'ev_p2', document_id: 'doc_a', doc_name: 'Paper A', page: 2, quote: 'Passage on page 2.' },
            { evidence_id: 'ev_p7', document_id: 'doc_a', doc_name: 'Paper A', page: 7, quote: 'Passage on page 7.' },
          ],
        },
      ],
    },
  }, meta);
  await new Promise(r => setTimeout(r, 600));
  const dbgA = thA.getDebugState();
  const clustersA = Array.from(dbgA.renderedClusters.values()).map(c => ({
    page: c.pageNo,
    agentKey: c.agentKey,
    tagText: c.tagText,
    ribbonCount: (c.els || []).filter(el => el.classList.contains('theatre-hl-ribbon')).length,
    pillTags: (c.els || []).filter(el => el.classList.contains('theatre-line-pill')).map(el => el.textContent),
  })).sort((x, y) => x.page - y.page);

  // --- 28b: Explicit parallel dispatch with retrieval + reader ---
  const thB = makeTheatre();
  thB.setVisible(true);
  thB.onLiveRunStart({ id: 'run_28b', status: 'processing', document_ids: ['doc_a'] }, meta);
  await new Promise(r => setTimeout(r, 20));
  await thB.onLiveRunUpdate({
    id: 'run_28b',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      motion_events: [
        {
          event_id: 'ev_par_2_7',
          sequence: 2,
          role: 'supervisor',
          event_type: 'parallel_dispatch',
          status: 'running',
          active_roles: ['retrieval', 'reader'],
          dispatched_tasks: [
            { role: 'retrieval', target_doc: 'doc_a' },
            { role: 'reader', target_doc: 'doc_a' },
          ],
          pages: [2, 7],
          targets: [
            { evidence_id: 'ev_p2', document_id: 'doc_a', doc_name: 'Paper A', page: 2, quote: 'Retrieval p2.' },
            { evidence_id: 'ev_p7', document_id: 'doc_a', doc_name: 'Paper A', page: 7, quote: 'Reader p7.' },
          ],
        },
      ],
    },
  }, meta);
  await new Promise(r => setTimeout(r, 40));
  const dbgB = thB.getDebugState();
  const clustersB = Array.from(dbgB.renderedClusters.values()).map(c => ({
    page: c.pageNo,
    agentKey: c.agentKey,
    tagText: c.tagText,
  })).sort((x, y) => x.page - y.page);

  console.log(JSON.stringify({
    clustersA,
    presenceA: dbgA.agentPresence,
    clustersB,
  }));
  process.exit(0);
})();
"""
    )
    ca = data["clustersA"]
    assert len(ca) == 2
    assert [c["page"] for c in ca] == [2, 7]
    assert all(c["agentKey"] == "retrieval" for c in ca), f"Expected all passages owned by A1 retrieval, got: {ca}"
    assert all(c["tagText"].startswith("A1") for c in ca), f"Expected A1 tags only, got: {ca}"
    assert all(c["ribbonCount"] >= 1 for c in ca), f"Expected both p.2 and p.7 ribbons flushed on A1 sweep: {ca}"
    assert not any("A2" in (t or "") for c in ca for t in c["pillTags"])
    assert "reader" not in data["presenceA"]

    cb = data["clustersB"]
    assert len(cb) == 2
    assert cb[0]["page"] == 2 and cb[0]["agentKey"] == "retrieval"
    assert cb[1]["page"] == 7 and cb[1]["agentKey"] == "reader"


# ---------------------------------------------------------------------------
# 29. A2 Reader location-only replay opens page without highlights/frames
#     (while direct evidence highlights), and A3 Summarizer replay uses
#     per-step/per-round claim counts + per-step "Tên PDF · Tr.X" chips
# ---------------------------------------------------------------------------
def test_29_reader_location_only_vs_direct_and_summarizer_per_round_sources():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};
const run = {
  id: 'run_29',
  status: 'completed',
  document_ids: ['doc_a', 'doc_b'],
  evidence_spans: [
    { id: 'ev_a2', document_id: 'doc_a', doc_name: 'Paper A', page_no: 2, quote: 'Alpha mechanism finding on page 2.' },
    { id: 'ev_a4', document_id: 'doc_a', doc_name: 'Paper A', page_no: 4, quote: 'Unrelated passage on page 4.', bbox: [0.1, 0.2, 0.5, 0.3] },
    { id: 'ev_b6', document_id: 'doc_b', doc_name: 'Paper B', page_no: 6, quote: 'Beta benchmark result on page 6.' },
  ],
  figures: [
    { id: 'fig_a4', document_id: 'doc_a', page: 4, bbox: [0.1, 0.4, 0.8, 0.7], caption: 'Figure 2' },
  ],
  verified_claims: [
    { claim_id: 'c_final', claim: 'Only one final verified claim.', evidence_ids: ['ev_b6'] },
  ],
  rejected_claims: [],
  reasoning_trace: [
    // Location-only Reader step on page 4 (NO figures/bbox/quote/evidence_ids on this event)
    {
      agent: 'reader',
      action: 'extract_figures',
      document_id: 'doc_a',
      page: 4,
      details: 'Kiểm tra bố cục trang 4.',
    },
    // Direct-evidence Reader step with explicit bbox + quote
    {
      agent: 'reader',
      action: 'read_text',
      document_id: 'doc_a',
      page: 4,
      targets: [{ evidence_id: 'ev_a4', document_id: 'doc_a', page: 4, quote: 'Explicit reader evidence.', bbox: [0.1, 0.2, 0.5, 0.3] }],
    },
    // Round 1 Summarizer: 4 approved claims (6 extracted) from Paper A p.2
    {
      agent: 'summarizer',
      action: 'synthesize_claims',
      round_index: 0,
      approved_claims_count: 4,
      extracted_claims_count: 6,
      evidence_ids: ['ev_a2'],
    },
    // Round 2 Summarizer: 2 approved claims from Paper B p.6
    {
      agent: 'summarizer',
      action: 'synthesize_claims',
      round_index: 1,
      approved_claims_count: 2,
      evidence_ids: ['ev_b6'],
    },
  ],
};

const sb = mod.compileRunToStoryboard(run, meta);
const readerSteps = sb.steps.filter(s => s.agentKey === 'reader');
const sumSteps = sb.steps.filter(s => s.agentKey === 'summarizer');

// Test Overlay playStep on location-only Reader vs direct-evidence Reader
let overlayHighlightCalls = 0;
const renderedPages = [];
const overlay = mod.createPdfAgentOverlay({
  getPageSlot: (p) => ({
    pageDiv: makeEl('div'),
    wrapper: fakePageWrap,
    textLayer: makeEl('div'),
    viewport: { width: 480, height: 640 },
    rendered: true,
    page: p,
  }),
  computeExactHighlightRects: () => {
    overlayHighlightCalls += 1;
    return { ribbons: [{ left: 12, top: 20, width: 100, height: 14 }], figureRect: null, clusterBounds: null };
  },
});

// Test Theatre trace-driven replay on location-only Reader phase
let theatreHlCalls = 0;
const theatre = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const id = preferredDocId || 'doc_a';
    return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' };
  },
  computeExactHighlightRects: () => {
    theatreHlCalls += 1;
    return { ribbons: [{ left: 12, top: 20, width: 100, height: 14 }], figureRect: null, clusterBounds: null };
  },
});

// Test InlineLiveMotionStage replay step rendering for Round 1 & Round 2 Summarizer (and single-doc Summarizer)
const stageHost = makeEl('div');
stageHost.isConnected = true;
const stage = mod.createInlineLiveMotionStage(stageHost, {});
stage.loadCompletedRun(run, meta);
const sumIdx1 = sb.steps.findIndex(s => s.agentKey === 'summarizer' && s.roundIndex === 1);
const sumIdx2 = sb.steps.findIndex(s => s.agentKey === 'summarizer' && s.roundIndex === 2);

const singleDocRun = {
  id: 'run_29_single',
  status: 'completed',
  document_ids: ['doc_a'],
  evidence_spans: [
    { id: 'ev_s2', document_id: 'doc_a', doc_name: 'Paper A', page_no: 2, quote: 'Single doc finding.' },
  ],
  reasoning_trace: [
    { agent: 'summarizer', action: 'synthesize_claims', round_index: 0, approved_claims_count: 3, evidence_ids: ['ev_s2'] },
  ],
};
const stageSingleHost = makeEl('div');
stageSingleHost.isConnected = true;
const stageSingle = mod.createInlineLiveMotionStage(stageSingleHost, {});
stageSingle.loadCompletedRun(singleDocRun, { documents: [{ id: 'doc_a', title: 'Paper A' }] });
const sbSingle = mod.compileRunToStoryboard(singleDocRun, { documents: [{ id: 'doc_a', title: 'Paper A' }] });

(async () => {
  await overlay.playStep(readerSteps[0], {
    resetBefore: true,
    ensurePageRendered: async (p) => { renderedPages.push(p); },
  });
  const afterLocOnlyOverlay = {
    hlCalls: overlayHighlightCalls,
    renderedPages: renderedPages.slice(),
  };

  await overlay.playStep(readerSteps[1], {
    resetBefore: true,
    ensurePageRendered: async (p) => { renderedPages.push(p); },
  });
  const afterDirectOverlay = {
    hlCalls: overlayHighlightCalls,
  };

  theatre.setVisible(true);
  theatre.openRun({
    id: 'run_29_th_loc',
    status: 'completed',
    document_ids: ['doc_a', 'doc_b'],
    evidence_spans: run.evidence_spans,
    figures: run.figures,
    reasoning_trace: [
      {
        agent: 'reader',
        action: 'extract_figures',
        live_pdf_snapshot: {
          role: 'reader',
          document_id: 'doc_b',
          pages: [6],
          targets: [],
        },
      },
    ],
  }, meta);
  await new Promise(r => setTimeout(r, 120));
  const dbgThLoc = theatre.getDebugState();

  const stageRoot = stageHost.querySelector('.inline-live-stage');
  stageRoot.isConnected = true;
  stage.startReplay(sumIdx1);
  stage.stopReplay();
  const stageRound1 = {
    metricsHtml: stageRoot.querySelector('.ils-spotlight-metrics').innerHTML,
    chipsHtml: stageRoot.querySelector('.ils-evidence-chips').innerHTML,
  };
  stage.startReplay(sumIdx2);
  stage.stopReplay();
  const stageRound2 = {
    metricsHtml: stageRoot.querySelector('.ils-spotlight-metrics').innerHTML,
    chipsHtml: stageRoot.querySelector('.ils-evidence-chips').innerHTML,
  };
  const singleSumIdx = sbSingle.steps.findIndex(s => s.agentKey === 'summarizer');
  const stageSingleRoot = stageSingleHost.querySelector('.inline-live-stage');
  stageSingleRoot.isConnected = true;
  stageSingle.startReplay(singleSumIdx);
  stageSingle.stopReplay();
  const stageSingleSum = {
    chipsHtml: stageSingleRoot.querySelector('.ils-evidence-chips').innerHTML,
  };

  console.log(JSON.stringify({
    reader0: {
      locationOnly: readerSteps[0].locationOnly,
      hasDirectEvidence: readerSteps[0].hasDirectEvidence,
      pdfPage: readerSteps[0].pdfPage,
      quote: readerSteps[0].quote,
      bbox: readerSteps[0].evidenceBbox,
      figureBox: readerSteps[0].figureBox,
    },
    reader1: {
      locationOnly: readerSteps[1].locationOnly,
      hasDirectEvidence: readerSteps[1].hasDirectEvidence,
      quote: readerSteps[1].quote,
    },
    afterLocOnlyOverlay,
    afterDirectOverlay,
    theatreLocOnly: {
      doc: dbgThLoc.mountedDocId,
      page: dbgThLoc.currentPage,
      hlCalls: theatreHlCalls,
      clusters: dbgThLoc.renderedClusters.size,
    },
    sumSteps: sumSteps.map(s => ({
      roundIndex: s.roundIndex,
      stepClaimsCount: s.stepClaimsCount,
      extractedClaimsCount: s.extractedClaimsCount,
      excerpt: s.excerpt,
      sourceLabels: (s.sourceChips || []).map(c => c.label),
    })),
    stageRound1,
    stageRound2,
    stageSingleSum,
  }));
  process.exit(0);
})();
"""
    )
    # A2 Reader location-only vs direct evidence
    r0 = data["reader0"]
    assert r0["locationOnly"] is True
    assert r0["hasDirectEvidence"] is False
    assert r0["pdfPage"] == 4
    assert r0["quote"] is None and r0["bbox"] is None and r0["figureBox"] is None
    assert data["afterLocOnlyOverlay"]["hlCalls"] == 0
    assert 4 in data["afterLocOnlyOverlay"]["renderedPages"]

    r1 = data["reader1"]
    assert r1["locationOnly"] is False
    assert r1["hasDirectEvidence"] is True
    assert data["afterDirectOverlay"]["hlCalls"] == 1

    th = data["theatreLocOnly"]
    assert th["doc"] == "doc_b" and th["page"] == 6
    assert th["hlCalls"] == 0 and th["clusters"] == 0

    # A3 Summarizer per-step / per-round counts + Tên PDF · Tr.X chips
    sums = data["sumSteps"]
    assert len(sums) == 2
    assert sums[0]["roundIndex"] == 1 and sums[0]["stepClaimsCount"] == 4
    assert "Vòng 1" in sums[0]["excerpt"] and "4 luận điểm" in sums[0]["excerpt"]
    assert sums[0]["sourceLabels"] == ["Paper A.pdf · Tr.2"]

    assert sums[1]["roundIndex"] == 2 and sums[1]["stepClaimsCount"] == 2
    assert "Vòng 2" in sums[1]["excerpt"] and "2 luận điểm" in sums[1]["excerpt"]
    assert sums[1]["sourceLabels"] == ["Paper B.pdf · Tr.6"]

    assert "4 luận điểm • Vòng 1" in data["stageRound1"]["metricsHtml"]
    assert "Paper A.pdf · Tr.2" in data["stageRound1"]["chipsHtml"]
    assert "Paper B" not in data["stageRound1"]["chipsHtml"]

    assert "2 luận điểm • Vòng 2" in data["stageRound2"]["metricsHtml"]
    assert "Paper B.pdf · Tr.6" in data["stageRound2"]["chipsHtml"]
    assert "Paper A" not in data["stageRound2"]["chipsHtml"]

    assert "Paper A.pdf · Tr.2" in data["stageSingleSum"]["chipsHtml"]


# ---------------------------------------------------------------------------
# 30. A4 Fact-Checker aggregate counts never over-color unmatched passages,
#     and A5 Writer uses citation_audit.references count (even when empty [])
#     with publication status rendered separately
# ---------------------------------------------------------------------------
def test_30_fact_checker_scoped_verdicts_and_writer_citation_audit_count():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = { documents: [{ id: 'doc_a', title: 'Paper A' }] };
const th = mod.createAgentTheatre({
  loadPdfForRun: async () => ({ pdfDoc: makeFakePdf('doc_a', 10), docId: 'doc_a', docName: 'Paper A' }),
  computeExactHighlightRects: ({ pageNo }) => ({
    ribbons: [{ left: 20, top: 30 + pageNo * 8, width: 120, height: 14 }],
    figureRect: null,
    clusterBounds: { left: 20, top: 30 + pageNo * 8, width: 120, height: 14 },
  }),
});

const overlayBoxSlots = {};
const overlay = mod.createPdfAgentOverlay({
  getPageSlot: (p) => {
    if (!overlayBoxSlots[p]) {
      const wrap = makeEl('div');
      wrap.dataset.page = String(p);
      wrap.isConnected = true;
      overlayBoxSlots[p] = {
        pageDiv: makeEl('div'),
        wrapper: wrap,
        textLayer: makeEl('div'),
        viewport: { width: 480, height: 640 },
        rendered: true,
      };
    }
    return overlayBoxSlots[p];
  },
  computeExactHighlightRects: () => ({
    ribbons: [{ left: 10, top: 20, width: 90, height: 12 }],
    figureRect: null,
    clusterBounds: null,
  }),
});

const evRet = {
  event_id: 'ev_fc_ret',
  sequence: 1,
  role: 'retrieval',
  event_type: 'node_completed',
  status: 'completed',
  pages: [2, 5],
  targets: [
    { evidence_id: 'ev_1', document_id: 'doc_a', doc_name: 'Paper A', page: 2, quote: 'First evidence span on page 2.' },
    { evidence_id: 'ev_2', document_id: 'doc_a', doc_name: 'Paper A', page: 5, quote: 'Second evidence span on page 5.' },
  ],
};
const evFcAggregateOnly = {
  event_id: 'ev_fc_agg',
  sequence: 2,
  role: 'fact_checker',
  event_type: 'node_completed',
  status: 'completed',
  stats: { support_count: 1, reject_count: 0 },
};
const evFcScopedEv1 = {
  event_id: 'ev_fc_scoped',
  sequence: 3,
  role: 'fact_checker',
  event_type: 'node_completed',
  status: 'completed',
  stats: { support_count: 1, reject_count: 0 },
  verified_evidence_ids: ['ev_1'],
};

function readClusters(theatreInst) {
  return Array.from(theatreInst.getDebugState().renderedClusters.values()).map(c => ({
    evidenceId: c.evidenceId,
    page: c.pageNo,
    vState: c.verificationState,
    hasVerifiedClass: (c.els || []).some(el => el.classList.contains('state-verified')),
  })).sort((a, b) => a.page - b.page);
}

(async () => {
  th.setVisible(true);
  th.onLiveRunStart({ id: 'run_30', status: 'processing', document_ids: ['doc_a'] }, meta);
  overlay.onLiveRunStart({ id: 'run_30', status: 'processing' });
  await new Promise(r => setTimeout(r, 20));

  // Step 1: Retrieval paints ev_1 (p.2) and ev_2 (p.5)
  const run1 = {
    id: 'run_30',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: { status: 'processing', running_tasks: [], motion_events: [evRet] },
  };
  await th.onLiveRunUpdate(run1, meta);
  overlay.onLiveRunUpdate(run1, {});
  await new Promise(r => setTimeout(r, 600));

  // Step 2: Fact-Checker sends ONLY aggregate support_count=1 (NO evidence/unit IDs)
  const run2 = {
    id: 'run_30',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      stats: { support_count: 1, reject_count: 0 },
      motion_events: [evRet, evFcAggregateOnly],
    },
  };
  await th.onLiveRunUpdate(run2, meta);
  overlay.onLiveRunUpdate(run2, {});
  await new Promise(r => setTimeout(r, 30));
  const afterAgg = {
    clusters: readClusters(th),
    stageText: th.getDebugState().stageText,
    overlayNliBadge: domById.pltbNliBadge.textContent,
    overlayVerifiedCount: Object.values(overlayBoxSlots).flatMap(s => s.wrapper.children || []).filter(c => c.classList.contains('is-verified')).length,
  };

  // Step 3: Fact-Checker sends explicit verified_evidence_ids: ['ev_1']
  const run3 = {
    id: 'run_30',
    status: 'processing',
    document_ids: ['doc_a'],
    live_progress: {
      status: 'processing',
      running_tasks: [],
      stats: { support_count: 1, reject_count: 0 },
      motion_events: [evRet, evFcAggregateOnly, evFcScopedEv1],
    },
  };
  await th.onLiveRunUpdate(run3, meta);
  overlay.onLiveRunUpdate(run3, {});
  await new Promise(r => setTimeout(r, 30));
  const afterScoped = {
    clusters: readClusters(th),
  };

  // --- A5 Writer: citation_audit with references: [] + 2 evidence_spans + INSUFFICIENT_EVIDENCE ---
  const writerEmptyAuditRun = {
    id: 'run_30_writer_empty',
    status: 'completed',
    document_ids: ['doc_a'],
    answer_status: 'INSUFFICIENT_EVIDENCE',
    evidence_spans: [
      { id: 'ev_1', document_id: 'doc_a', doc_name: 'Paper A', page_no: 2, quote: 'Span 1.' },
      { id: 'ev_2', document_id: 'doc_a', doc_name: 'Paper A', page_no: 5, quote: 'Span 2.' },
    ],
    citation_audit: { references: [] },
    reasoning_trace: [
      { agent: 'writer', action: 'citation_audit', references: [] },
      { agent: 'writer', action: 'publication_gate_applied', policy: 'strict', answer_status: 'INSUFFICIENT_EVIDENCE', allowed_claim_ids: [], blocked_claim_ids: ['c1'] },
    ],
  };
  const sbEmpty = mod.compileRunToStoryboard(writerEmptyAuditRun, meta);
  const auditStepEmpty = sbEmpty.steps.find(s => s.action === 'citation_audit');
  const gateStepEmpty = sbEmpty.steps.find(s => s.action === 'publication_gate_applied');

  const stageHost = makeEl('div');
  const stage = mod.createInlineLiveMotionStage(stageHost, {});
  stage.loadCompletedRun(writerEmptyAuditRun, meta);
  const terminalMetricsHtml = stageHost.querySelector('.inline-live-stage').querySelector('.ils-spotlight-metrics').innerHTML;

  // Control: citation_audit with 1 reference while evidence_spans has 2 spans -> citationCount === 1
  const writerOneRefRun = {
    id: 'run_30_writer_one',
    status: 'completed',
    document_ids: ['doc_a'],
    answer_status: 'SUPPORTED',
    evidence_spans: writerEmptyAuditRun.evidence_spans,
    citation_audit: { references: [{ page: 2, document_id: 'doc_a', quote: 'Span 1.' }] },
    reasoning_trace: [
      { agent: 'writer', action: 'citation_audit', references: [{ page: 2, document_id: 'doc_a', quote: 'Span 1.' }] },
    ],
  };
  const sbOne = mod.compileRunToStoryboard(writerOneRefRun, meta);
  const auditStepOne = sbOne.steps.find(s => s.action === 'citation_audit');

  // Theatre manuscriptMeta on empty audit run
  th.openRun(writerEmptyAuditRun, meta);
  await new Promise(r => setTimeout(r, 30));
  const theatreMetaHtml = domById.theatreManuscriptMeta.innerHTML;

  console.log(JSON.stringify({
    afterAgg,
    afterScoped,
    writerEmpty: {
      sbCitationCount: sbEmpty.citationCount,
      sbHasCitationAudit: sbEmpty.hasCitationAudit,
      sbPubStatus: sbEmpty.publicationStatus,
      sbPubLabel: sbEmpty.publicationStatusLabel,
      auditStepCount: auditStepEmpty?.citationCount,
      auditStepExcerpt: auditStepEmpty?.excerpt,
      gateStepExcerpt: gateStepEmpty?.excerpt,
      terminalMetricsHtml,
      theatreMetaHtml,
    },
    writerOne: {
      sbCitationCount: sbOne.citationCount,
      auditStepCount: auditStepOne?.citationCount,
      auditStepExcerpt: auditStepOne?.excerpt,
    },
  }));
  process.exit(0);
})();
"""
    )
    # A4 Fact-Checker: aggregate SUPPORT=1 without IDs leaves BOTH passages un-verified
    agg = data["afterAgg"]
    assert len(agg["clusters"]) == 2
    assert all(c["vState"] == "retrieved" and not c["hasVerifiedClass"] for c in agg["clusters"]), (
        f"Aggregate SUPPORT=1 without IDs must NOT mark passages verified: {agg['clusters']}"
    )
    assert "✓ 1" in agg["stageText"]
    assert "✓1" in agg["overlayNliBadge"]
    assert agg["overlayVerifiedCount"] == 0

    # Scoped verified_evidence_ids: ['ev_1'] marks ONLY ev_1 as verified, ev_2 stays retrieved
    sc = data["afterScoped"]["clusters"]
    assert sc[0]["evidenceId"] == "ev_1" and sc[0]["vState"] == "verified" and sc[0]["hasVerifiedClass"] is True
    assert sc[1]["evidenceId"] == "ev_2" and sc[1]["vState"] == "retrieved" and sc[1]["hasVerifiedClass"] is False

    # A5 Writer: empty citation_audit.references -> 0 sources, never inflated by evidence_spans.length (2)
    we = data["writerEmpty"]
    assert we["sbHasCitationAudit"] is True
    assert we["sbCitationCount"] == 0
    assert we["auditStepCount"] == 0
    assert "Đã kiểm toán 0 nguồn trích dẫn PDF hợp lệ." in we["auditStepExcerpt"]
    assert "2 nguồn" not in we["auditStepExcerpt"]
    assert we["sbPubStatus"] == "INSUFFICIENT_EVIDENCE"
    assert we["sbPubLabel"] == "Chưa đủ chứng cứ"
    assert "Kiểm toán: 0 nguồn" in we["terminalMetricsHtml"]
    assert "Xuất bản: Chưa đủ chứng cứ" in we["terminalMetricsHtml"]
    assert "Kiểm toán: 0 nguồn" in we["theatreMetaHtml"]
    assert "Xuất bản: Chưa đủ chứng cứ" in we["theatreMetaHtml"]

    wo = data["writerOne"]
    assert wo["sbCitationCount"] == 1
    assert wo["auditStepCount"] == 1
    assert "Đã kiểm toán 1 nguồn trích dẫn PDF hợp lệ." in wo["auditStepExcerpt"]


# ---------------------------------------------------------------------------
# 31. P1: Multi-PDF A3 source chips derive strictly from per-target (doc, page)
#     pairs — NEVER combine multi-doc snapshot.pages with primary doc ID
# ---------------------------------------------------------------------------
def test_31_a3_multidoc_source_chips_no_phantom_cross_pdf_from_pages():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};
const spans = [
  { id: 'ev_a2', document_id: 'doc_a', doc_name: 'Paper A', page_no: 2, quote: 'Finding A page 2.' },
  { id: 'ev_b7', document_id: 'doc_b', doc_name: 'Paper B', page_no: 7, quote: 'Finding B page 7.' },
];

// Case 31a: targets on A p.2 & B p.7 + snapshot.pages=[2,7] & snapshot.document_id='doc_a'
const run31a = {
  id: 'run_31a',
  status: 'completed',
  document_ids: ['doc_a', 'doc_b'],
  evidence_spans: spans,
  reasoning_trace: [
    {
      agent: 'summarizer',
      action: 'synthesize_claims',
      round_index: 0,
      approved_claims_count: 2,
      live_pdf_snapshot: {
        role: 'summarizer',
        document_id: 'doc_a',
        pages: [2, 7],
        targets: [
          { evidence_id: 'ev_a2', document_id: 'doc_a', doc_name: 'Paper A', page: 2, quote: 'Finding A page 2.' },
          { evidence_id: 'ev_b7', document_id: 'doc_b', doc_name: 'Paper B', page: 7, quote: 'Finding B page 7.' },
        ],
      },
    },
  ],
};
const sb31a = mod.compileRunToStoryboard(run31a, meta);
const sum31a = sb31a.steps.find(s => s.agentKey === 'summarizer');

// Inline Stage rendering for 31a
const stageHost = makeEl('div');
const stage = mod.createInlineLiveMotionStage(stageHost, {});
stage.loadCompletedRun(run31a, meta);
const stageRoot = stageHost.querySelector('.inline-live-stage');
stageRoot.isConnected = true;
stage.startReplay(sb31a.steps.indexOf(sum31a));
stage.stopReplay();
const inlineChips31a = stageRoot.querySelector('.ils-evidence-chips').innerHTML;

// Case 31b: evidence_ids ['ev_a2', 'ev_b7'] + snapshot.pages=[2,7] & snapshot.document_id='doc_a'
const run31b = {
  id: 'run_31b',
  status: 'completed',
  document_ids: ['doc_a', 'doc_b'],
  evidence_spans: spans,
  reasoning_trace: [
    {
      agent: 'summarizer',
      action: 'synthesize_claims',
      round_index: 0,
      approved_claims_count: 2,
      evidence_ids: ['ev_a2', 'ev_b7'],
      live_pdf_snapshot: {
        role: 'summarizer',
        document_id: 'doc_a',
        pages: [2, 7],
      },
    },
  ],
};
const sum31b = mod.compileRunToStoryboard(run31b, meta).steps.find(s => s.agentKey === 'summarizer');

// Case 31c: Single unambiguous document + bare pages=[2,5] (no targets) -> SHOULD infer A p.2 and A p.5
const run31c = {
  id: 'run_31c',
  status: 'completed',
  document_ids: ['doc_a', 'doc_b'],
  evidence_spans: spans,
  reasoning_trace: [
    {
      agent: 'summarizer',
      action: 'synthesize_claims',
      round_index: 0,
      document_id: 'doc_a',
      pages: [2, 5],
    },
  ],
};
const sum31c = mod.compileRunToStoryboard(run31c, meta).steps.find(s => s.agentKey === 'summarizer');

// Case 31d: Multi-doc run with bare pages=[2,7] and NO document_id/targets -> ambiguous -> NO fabricated chips
const run31d = {
  id: 'run_31d',
  status: 'completed',
  document_ids: ['doc_a', 'doc_b'],
  evidence_spans: spans,
  reasoning_trace: [
    {
      agent: 'summarizer',
      action: 'synthesize_claims',
      round_index: 0,
      pages: [2, 7],
    },
  ],
};
const sum31d = mod.compileRunToStoryboard(run31d, meta).steps.find(s => s.agentKey === 'summarizer');

console.log(JSON.stringify({
  labels31a: (sum31a.sourceChips || []).map(c => c.label),
  inlineChips31a,
  labels31b: (sum31b.sourceChips || []).map(c => c.label),
  labels31c: (sum31c.sourceChips || []).map(c => c.label),
  labels31d: (sum31d.sourceChips || []).map(c => c.label),
}));
process.exit(0);
"""
    )
    assert data["labels31a"] == ["Paper A.pdf · Tr.2", "Paper B.pdf · Tr.7"], (
        f"Unexpected cross-PDF phantom chip in 31a: {data['labels31a']}"
    )
    assert "Paper A.pdf · Tr.2" in data["inlineChips31a"]
    assert "Paper B.pdf · Tr.7" in data["inlineChips31a"]
    assert "Paper A.pdf · Tr.7" not in data["inlineChips31a"]

    assert data["labels31b"] == ["Paper A.pdf · Tr.2", "Paper B.pdf · Tr.7"]
    assert data["labels31c"] == ["Paper A.pdf · Tr.2", "Paper A.pdf · Tr.5"]
    assert data["labels31d"] == []


# ---------------------------------------------------------------------------
# 32. P1: Multi-round A4 Fact-Checker replay uses strictly per-step / per-round
#     sources & verdict counts (NEVER leaks end-of-run verified_claims / SUPPORT
#     from Round 2 back onto Round 1)
# ---------------------------------------------------------------------------
def test_32_a4_replay_scoped_per_round_no_end_of_run_leak():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};
const run = {
  id: 'run_32_fc_rounds',
  status: 'completed',
  document_ids: ['doc_a', 'doc_b'],
  evidence_spans: [
    { id: 'ev_a2', document_id: 'doc_a', doc_name: 'Paper A', page_no: 2, quote: 'Round 1 candidate text.' },
    { id: 'ev_b7', document_id: 'doc_b', doc_name: 'Paper B', page_no: 7, quote: 'Verified benchmark on Paper B page 7.' },
  ],
  verified_claims: [
    { claim_id: 'c_r2', claim: 'Paper B page 7 verified claim.', evidence_ids: ['ev_b7'] },
  ],
  rejected_claims: [],
  reasoning_trace: [
    // Round 1 Fact-Checker: missing sources & no verdict counts yet
    {
      agent: 'fact_checker',
      action: 'verify_claims',
      round_index: 0,
      details: 'Thiếu bằng chứng, đề nghị truy hồi bổ sung.',
    },
    // Round 2 Fact-Checker: verifies Paper B page 7 with SUPPORT=1
    {
      agent: 'fact_checker',
      action: 'verify_claims',
      round_index: 1,
      support_count: 1,
      reject_count: 0,
      verified_evidence_ids: ['ev_b7'],
    },
  ],
};

const sb = mod.compileRunToStoryboard(run, meta);
const fcSteps = sb.steps.filter(s => s.agentKey === 'fact_checker');

const stageHost = makeEl('div');
const stage = mod.createInlineLiveMotionStage(stageHost, {});
stage.loadCompletedRun(run, meta);
const stageRoot = stageHost.querySelector('.inline-live-stage');
stageRoot.isConnected = true;

stage.startReplay(sb.steps.indexOf(fcSteps[0]));
stage.stopReplay();
const stageR1 = {
  metricsHtml: stageRoot.querySelector('.ils-spotlight-metrics').innerHTML,
  chipsHtml: stageRoot.querySelector('.ils-evidence-chips').innerHTML,
};

stage.startReplay(sb.steps.indexOf(fcSteps[1]));
stage.stopReplay();
const stageR2 = {
  metricsHtml: stageRoot.querySelector('.ils-spotlight-metrics').innerHTML,
  chipsHtml: stageRoot.querySelector('.ils-evidence-chips').innerHTML,
};

console.log(JSON.stringify({
  fcCount: fcSteps.length,
  r1: {
    roundIndex: fcSteps[0]?.roundIndex,
    pdfDocId: fcSteps[0]?.pdfDocId,
    pdfPage: fcSteps[0]?.pdfPage,
    quote: fcSteps[0]?.quote,
    supportCount: fcSteps[0]?.supportCount,
    rejectCount: fcSteps[0]?.rejectCount,
    verificationState: fcSteps[0]?.verificationState,
    sourceLabels: (fcSteps[0]?.sourceChips || []).map(c => c.label),
    excerpt: fcSteps[0]?.excerpt,
  },
  r2: {
    roundIndex: fcSteps[1]?.roundIndex,
    pdfDocId: fcSteps[1]?.pdfDocId,
    pdfPage: fcSteps[1]?.pdfPage,
    quote: fcSteps[1]?.quote,
    supportCount: fcSteps[1]?.supportCount,
    rejectCount: fcSteps[1]?.rejectCount,
    verificationState: fcSteps[1]?.verificationState,
    sourceLabels: (fcSteps[1]?.sourceChips || []).map(c => c.label),
    excerpt: fcSteps[1]?.excerpt,
  },
  stageR1,
  stageR2,
}));
process.exit(0);
"""
    )
    assert data["fcCount"] == 2
    r1 = data["r1"]
    assert r1["roundIndex"] == 1
    assert r1["pdfDocId"] is None and r1["pdfPage"] is None and r1["quote"] is None
    assert r1["supportCount"] is None and r1["rejectCount"] is None
    assert r1["sourceLabels"] == []
    assert "Vòng 1" in r1["excerpt"]
    assert "SUPPORT(1)" not in r1["excerpt"]
    assert "Paper B" not in r1["excerpt"] and "Tr.7" not in r1["excerpt"]
    assert "✓ 1" not in data["stageR1"]["metricsHtml"]
    assert "Paper B" not in data["stageR1"]["chipsHtml"]

    r2 = data["r2"]
    assert r2["roundIndex"] == 2
    assert r2["pdfDocId"] == "doc_b" and r2["pdfPage"] == 7
    assert r2["supportCount"] == 1 and r2["rejectCount"] == 0
    assert r2["verificationState"] == "verified"
    assert r2["sourceLabels"] == ["Paper B.pdf · Tr.7"]
    assert "Vòng 2" in r2["excerpt"] and "SUPPORT(1)" in r2["excerpt"]
    assert "✓ 1" in data["stageR2"]["metricsHtml"]
    assert "Paper B.pdf · Tr.7" in data["stageR2"]["chipsHtml"]


# ---------------------------------------------------------------------------
# 33. P2: Late completion from an older retry attempt (attempt 1 with Source B
#     arriving after attempt 2 completed with Source A) is rejected uniformly
#     by reduceLiveMotionState (latestEvidenceEvent), pickLiveSidecarTarget,
#     InlineLiveMotionStage chips, PdfAgentOverlay, and AgentTheatre
# ---------------------------------------------------------------------------
def test_33_live_stale_retry_attempt_ignored_by_reducer_chips_sidecar_and_overlay():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};

const evStart1 = {
  event_id: 'ev_start_a1',
  sequence: 1,
  task_id: 't_ret',
  role: 'retrieval',
  attempt: 1,
  event_type: 'task_started',
  status: 'running',
};
const evTimeout1 = {
  event_id: 'ev_timeout_a1',
  sequence: 2,
  task_id: 't_ret',
  role: 'retrieval',
  attempt: 1,
  event_type: 'task_timed_out',
  status: 'timed_out',
  will_retry: true,
};
const evRetry2 = {
  event_id: 'ev_retry_a2',
  sequence: 3,
  task_id: 't_ret',
  role: 'retrieval',
  attempt: 2,
  event_type: 'task_retried',
  status: 'running',
};
const evDone2SourceA = {
  event_id: 'ev_done_a2_srcA',
  sequence: 4,
  task_id: 't_ret',
  role: 'retrieval',
  attempt: 2,
  event_type: 'task_completed',
  status: 'completed',
  document_id: 'doc_a',
  pages: [3],
  targets: [
    { evidence_id: 'ev_a3', document_id: 'doc_a', doc_name: 'Paper A', page: 3, quote: 'Fresh attempt-2 evidence in Source A.' },
  ],
};
const evLate1SourceB = {
  event_id: 'ev_late_a1_srcB',
  sequence: 5,
  task_id: 't_ret',
  role: 'retrieval',
  attempt: 1,
  event_type: 'task_completed',
  status: 'completed',
  document_id: 'doc_b',
  pages: [9],
  targets: [
    { evidence_id: 'ev_b9', document_id: 'doc_b', doc_name: 'Paper B', page: 9, quote: 'Stale attempt-1 evidence in Source B.' },
  ],
};

const runPoll1 = {
  id: 'run_33_retry',
  status: 'processing',
  document_ids: ['doc_a', 'doc_b'],
  live_progress: {
    status: 'processing',
    running_tasks: [],
    motion_events: [evStart1, evTimeout1, evRetry2, evDone2SourceA],
  },
};
const runPoll2Late = {
  id: 'run_33_retry',
  status: 'processing',
  document_ids: ['doc_a', 'doc_b'],
  live_progress: {
    status: 'processing',
    running_tasks: [],
    motion_events: [evStart1, evTimeout1, evRetry2, evDone2SourceA, evLate1SourceB],
  },
};

const norm2 = mod.normalizeMotionEvents(runPoll2Late, meta);
const ms2 = mod.reduceLiveMotionState(norm2, runPoll2Late.live_progress, 'processing');

const sidecarNoCursor = mod.pickLiveSidecarTarget(runPoll2Late, null);
const sidecarAfterA2 = mod.pickLiveSidecarTarget(runPoll2Late, { eventId: 'ev_done_a2_srcA', sequence: 4 });

// Inline Stage
const stageHost = makeEl('div');
const stage = mod.createInlineLiveMotionStage(stageHost, {});
stage.onLiveRunStart({ id: 'run_33_retry', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
stage.onLiveRunUpdate(runPoll1, meta);
stage.onLiveRunUpdate(runPoll2Late, meta);
const inlineChipsAfterLate = stageHost.querySelector('.inline-live-stage').querySelector('.ils-evidence-chips').innerHTML;

// Overlay
const overlayPaintedTargets = [];
const overlay = mod.createPdfAgentOverlay({
  getPageSlot: (p) => {
    const wrap = makeEl('div');
    wrap.dataset.page = String(p);
    wrap.isConnected = true;
    return { pageDiv: makeEl('div'), wrapper: wrap, textLayer: makeEl('div'), viewport: { width: 480, height: 640 }, rendered: true };
  },
  computeExactHighlightRects: ({ pageNo, quote }) => {
    overlayPaintedTargets.push({ pageNo, quote });
    return { ribbons: [{ left: 10, top: 20, width: 90, height: 12 }], figureRect: null, clusterBounds: null };
  },
});
overlay.onLiveRunStart({ id: 'run_33_retry', status: 'processing' });
overlay.onLiveRunUpdate(runPoll1, {});
const overlayAfterPoll1 = overlayPaintedTargets.slice();
overlay.onLiveRunUpdate(runPoll2Late, {});
const overlayAfterPoll2 = overlayPaintedTargets.slice();

// Theatre
const theatre = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const id = preferredDocId || 'doc_a';
    return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' };
  },
  computeExactHighlightRects: ({ pageNo }) => ({
    ribbons: [{ left: 16, top: 30 + pageNo * 5, width: 110, height: 14 }],
    figureRect: null,
    clusterBounds: { left: 16, top: 30 + pageNo * 5, width: 110, height: 14 },
  }),
});

(async () => {
  theatre.setVisible(true);
  theatre.onLiveRunStart({ id: 'run_33_retry', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 20));
  await theatre.onLiveRunUpdate(runPoll1, meta);
  await new Promise(r => setTimeout(r, 30));
  await theatre.onLiveRunUpdate(runPoll2Late, meta);
  await new Promise(r => setTimeout(r, 30));
  const thDbg = theatre.getDebugState();

  console.log(JSON.stringify({
    reducer: {
      latestAcceptedId: ms2.latestAcceptedEvent?.event_id,
      latestEvidenceId: ms2.latestEvidenceEvent?.event_id,
      latestEvidenceDoc: ms2.latestEvidenceEvent?.document_id,
      acceptedHasA2: ms2.acceptedEventIds.has('ev_done_a2_srcA'),
      acceptedHasLateA1: ms2.acceptedEventIds.has('ev_late_a1_srcB'),
    },
    sidecarNoCursor: sidecarNoCursor ? { eventId: sidecarNoCursor.eventId, docRef: sidecarNoCursor.docRef, page: sidecarNoCursor.page } : null,
    sidecarAfterA2,
    inlineChipsAfterLate,
    overlayAfterPoll1,
    overlayAfterPoll2,
    theatre: {
      mountedDocId: thDbg.mountedDocId,
      currentPage: thDbg.currentPage,
      clusterDocs: Array.from(thDbg.renderedClusters.values()).map(c => c.docId),
      clusterPages: Array.from(thDbg.renderedClusters.values()).map(c => c.pageNo),
    },
  }));
  process.exit(0);
})();
"""
    )
    red = data["reducer"]
    assert red["latestAcceptedId"] == "ev_done_a2_srcA"
    assert red["latestEvidenceId"] == "ev_done_a2_srcA", f"Stale attempt 1 polluted latestEvidenceEvent: {red}"
    assert red["latestEvidenceDoc"] == "doc_a"
    assert red["acceptedHasA2"] is True
    assert red["acceptedHasLateA1"] is False

    assert data["sidecarNoCursor"] == {"eventId": "ev_done_a2_srcA", "docRef": "doc_a", "page": 3}
    assert data["sidecarAfterA2"] is None, f"Stale attempt 1 must NOT trigger sidecar navigation: {data['sidecarAfterA2']}"

    assert "Tr.3" in data["inlineChipsAfterLate"]
    assert "Tr.9" not in data["inlineChipsAfterLate"]
    assert "Paper B" not in data["inlineChipsAfterLate"]

    assert len(data["overlayAfterPoll1"]) == 1 and data["overlayAfterPoll1"][0]["pageNo"] == 3
    assert data["overlayAfterPoll2"] == data["overlayAfterPoll1"], (
        f"Stale attempt 1 must NOT repaint overlay: {data['overlayAfterPoll2']}"
    )

    th = data["theatre"]
    assert th["mountedDocId"] == "doc_a" and th["currentPage"] == 3
    assert th["clusterDocs"] == ["doc_a"] and th["clusterPages"] == [3]


# ---------------------------------------------------------------------------
# 34. P1: After >80 events evict attempt-2 completion (PDF A) from the backend
#     ring buffer, backend-authoritative `accepted=False` + preserved
#     `latest_accepted_evidence_event` prevent late attempt-1 (PDF B) from
#     hijacking sidecar PDF, reducer, Inline chips, Overlay, or Theatre
# ---------------------------------------------------------------------------
def test_34_over_80_events_evicts_attempt2_backend_acceptance_blocks_stale_attempt1_pdf():
    svc = ResearchRunService()
    run_id = "run_34_over80_retry"
    svc._record_live_progress(
        run_id,
        _build_initial_live_progress(
            run_id,
            "Multi-PDF over-80 retry test",
            [{"id": "doc_a", "name": "Paper A"}, {"id": "doc_b", "name": "Paper B"}],
        ),
    )

    svc._on_live_motion_event(
        run_id,
        build_motion_event(
            run_id=run_id,
            event_id="ev_34_s1",
            task_id="t_ret",
            role="retrieval",
            event_type="task_started",
            status="running",
            attempt=1,
        ),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(
            run_id=run_id,
            event_id="ev_34_t1",
            task_id="t_ret",
            role="retrieval",
            event_type="task_timed_out",
            status="timed_out",
            attempt=1,
            will_retry=True,
        ),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(
            run_id=run_id,
            event_id="ev_34_r2",
            task_id="t_ret",
            role="retrieval",
            event_type="task_retried",
            status="running",
            attempt=2,
        ),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(
            run_id=run_id,
            event_id="ev_34_a2_pdfA",
            task_id="t_ret",
            role="retrieval",
            event_type="task_completed",
            status="completed",
            attempt=2,
            document_id="doc_a",
            evidence_refs=[
                {
                    "evidence_id": "ev_a3",
                    "document_id": "doc_a",
                    "doc_name": "Paper A",
                    "page": 3,
                    "quote": "Attempt 2 winning finding in Paper A.",
                }
            ],
        ),
    )
    lp_before_evict = svc.get_live_progress(run_id)
    assert lp_before_evict is not None
    ev_a2_seq = next(e["sequence"] for e in lp_before_evict["motion_events"] if e["event_id"] == "ev_34_a2_pdfA")

    # Push 85 unrelated filler events so `ev_34_a2_pdfA` rolls out of the 80-event ring buffer
    for i in range(85):
        svc._on_live_motion_event(
            run_id,
            build_motion_event(
                run_id=run_id,
                event_id=f"ev_34_filler_{i:03d}",
                task_id=f"t_fill_{i}",
                role="reader",
                event_type="task_started",
                status="running",
                attempt=1,
            ),
        )

    # Now late attempt-1 completion arrives with stale PDF B page 9!
    svc._on_live_motion_event(
        run_id,
        build_motion_event(
            run_id=run_id,
            event_id="ev_34_late_a1_pdfB",
            task_id="t_ret",
            role="retrieval",
            event_type="task_completed",
            status="completed",
            attempt=1,
            document_id="doc_b",
            evidence_refs=[
                {
                    "evidence_id": "ev_b9",
                    "document_id": "doc_b",
                    "doc_name": "Paper B",
                    "page": 9,
                    "quote": "Stale attempt 1 finding in Paper B.",
                }
            ],
        ),
    )

    lp_after = svc.get_live_progress(run_id)
    assert lp_after is not None
    ids_in_buf = [e["event_id"] for e in lp_after["motion_events"]]
    assert "ev_34_a2_pdfA" not in ids_in_buf, "Expected attempt-2 event to be evicted past 80-event buffer"
    late_ev = next(e for e in lp_after["motion_events"] if e["event_id"] == "ev_34_late_a1_pdfB")
    assert late_ev["accepted"] is False
    assert lp_after["latest_accepted_evidence_event"]["event_id"] == "ev_34_a2_pdfA"

    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + f"\nconst lpBefore = {json.dumps(lp_before_evict)};\n"
        + f"const lpAfter = {json.dumps(lp_after)};\n"
        + f"const evA2Seq = {int(ev_a2_seq)};\n"
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};
const runBefore = { id: 'run_34_over80_retry', status: 'processing', document_ids: ['doc_a', 'doc_b'], live_progress: lpBefore };
const runAfter = { id: 'run_34_over80_retry', status: 'processing', document_ids: ['doc_a', 'doc_b'], live_progress: lpAfter };

const normAfter = mod.normalizeMotionEvents(runAfter, meta);
const msAfter = mod.reduceLiveMotionState(normAfter, lpAfter, 'processing');

const sidecarFresh = mod.pickLiveSidecarTarget(runAfter, null);
const sidecarIncremental = mod.pickLiveSidecarTarget(runAfter, { eventId: 'ev_34_a2_pdfA', sequence: evA2Seq });

// Inline Stage receives post-eviction payload
const stageHost = makeEl('div');
const stage = mod.createInlineLiveMotionStage(stageHost, {});
stage.onLiveRunStart({ id: 'run_34_over80_retry', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
stage.onLiveRunUpdate(runAfter, meta);
const chipsAfter = stageHost.querySelector('.inline-live-stage').querySelector('.ils-evidence-chips').innerHTML;

// Overlay receives poll before eviction (paints PDF A p.3), then poll after eviction with late PDF B
const overlayPainted = [];
const overlay = mod.createPdfAgentOverlay({
  getPageSlot: (p) => {
    const w = makeEl('div');
    w.dataset.page = String(p);
    w.isConnected = true;
    return { pageDiv: makeEl('div'), wrapper: w, textLayer: makeEl('div'), viewport: { width: 480, height: 640 }, rendered: true };
  },
  computeExactHighlightRects: ({ pageNo, quote }) => {
    overlayPainted.push({ pageNo, quote });
    return { ribbons: [{ left: 10, top: 20, width: 90, height: 12 }], figureRect: null, clusterBounds: null };
  },
});
overlay.onLiveRunStart({ id: 'run_34_over80_retry', status: 'processing' });
overlay.onLiveRunUpdate(runBefore, {});
overlay.onLiveRunUpdate(runAfter, {});

// Theatre receives poll before eviction (mounts doc_a p.3), then poll after eviction with late PDF B
const theatre = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const id = preferredDocId || 'doc_a';
    return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' };
  },
  computeExactHighlightRects: ({ pageNo }) => ({
    ribbons: [{ left: 16, top: 30 + pageNo * 5, width: 110, height: 14 }],
    figureRect: null,
    clusterBounds: { left: 16, top: 30 + pageNo * 5, width: 110, height: 14 },
  }),
});

(async () => {
  theatre.setVisible(true);
  theatre.onLiveRunStart({ id: 'run_34_over80_retry', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 20));
  await theatre.onLiveRunUpdate(runBefore, meta);
  await new Promise(r => setTimeout(r, 25));
  await theatre.onLiveRunUpdate(runAfter, meta);
  await new Promise(r => setTimeout(r, 25));
  const dbg = theatre.getDebugState();

  console.log(JSON.stringify({
    reducer: {
      acceptedHasLate: msAfter.acceptedEventIds.has('ev_34_late_a1_pdfB'),
      latestEvidenceId: msAfter.latestEvidenceEvent?.event_id,
      latestEvidenceDoc: msAfter.latestEvidenceEvent?.document_id,
    },
    sidecarFresh: sidecarFresh ? { eventId: sidecarFresh.eventId, docRef: sidecarFresh.docRef, page: sidecarFresh.page } : null,
    sidecarIncremental,
    chipsAfter,
    overlayPainted,
    theatre: {
      mountedDocId: dbg.mountedDocId,
      currentPage: dbg.currentPage,
      clusterDocs: Array.from(dbg.renderedClusters.values()).map(c => c.docId),
    },
  }));
  process.exit(0);
})();
"""
    )
    red = data["reducer"]
    assert red["acceptedHasLate"] is False
    assert red["latestEvidenceId"] == "ev_34_a2_pdfA"
    assert red["latestEvidenceDoc"] == "doc_a"

    assert data["sidecarFresh"] == {"eventId": "ev_34_a2_pdfA", "docRef": "doc_a", "page": 3}
    assert data["sidecarIncremental"] is None

    assert "Tr.3" in data["chipsAfter"]
    assert "Tr.9" not in data["chipsAfter"] and "Paper B" not in data["chipsAfter"]

    assert len(data["overlayPainted"]) == 1 and data["overlayPainted"][0]["pageNo"] == 3
    assert data["theatre"]["mountedDocId"] == "doc_a"
    assert data["theatre"]["currentPage"] == 3
    assert data["theatre"]["clusterDocs"] == ["doc_a"]


# ---------------------------------------------------------------------------
# 35. P2: Valid node-level `agent_handoff` / `node_completed` after retry
#     succeeds on attempt 2 is NEVER rejected by default attempt=1 filtering
# ---------------------------------------------------------------------------
def test_35_node_level_handoff_after_retry_accepted_by_backend_and_frontend():
    # Part A: Real backend `_record_node_step_progress` after attempt-2 completion
    svc = ResearchRunService()
    run_id = "run_35_handoff_retry"
    svc._record_live_progress(
        run_id,
        _build_initial_live_progress(run_id, "Retry then handoff", [{"id": "doc_a", "name": "Paper A"}]),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="e35_s1", task_id="t_fc", role="fact_checker", event_type="task_started", status="running", attempt=1),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="e35_to1", task_id="t_fc", role="fact_checker", event_type="task_timed_out", status="timed_out", attempt=1, will_retry=True),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="e35_r2", task_id="t_fc", role="fact_checker", event_type="task_retried", status="running", attempt=2),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="e35_c2", task_id="t_fc", role="fact_checker", event_type="task_completed", status="completed", attempt=2),
    )
    handoff_snap = _build_live_step_snapshot(
        "fact_checker_node",
        {
            "reasoning_trace": [
                {
                    "agent": "fact_checker",
                    "action": "peer_handoff_executed",
                    "sender": "fact_checker",
                    "recipient": "retrieval",
                    "reason": "missing_attribute",
                    "task_id": "t_fc",
                    "executed_task_ids": ["t_fc"],
                }
            ],
        },
        {"retry_count": 0},
        [{"id": "doc_a", "name": "Paper A"}],
        step=2,
        elapsed=0.4,
        run_id=run_id,
    )
    committed_handoff = svc._record_node_step_progress(
        run_id,
        handoff_snap,
        "Retry then handoff",
        [{"id": "doc_a", "name": "Paper A"}],
    )
    assert committed_handoff is not None
    assert committed_handoff["accepted"] is True
    assert committed_handoff["attempt"] == 2
    lp_backend = svc.get_live_progress(run_id)
    assert lp_backend is not None

    # Part B: Frontend accepts BOTH backend payload AND synthetic default `attempt: 1` node-level
    # `agent_handoff` without `accepted` flag, while STILL rejecting stale `task_completed(attempt=1)`!
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + f"\nconst lpBackend = {json.dumps(lp_backend)};\n"
        + f"const handoffEid = {json.dumps(committed_handoff['event_id'])};\n"
        + """
const normBackend = mod.normalizeMotionEvents({ id: 'run_35_handoff_retry', status: 'processing', live_progress: lpBackend });
const msBackend = mod.reduceLiveMotionState(normBackend, lpBackend, 'processing');

const syntheticRun = {
  id: 'run_35_synth',
  status: 'processing',
  live_progress: {
    status: 'processing',
    running_tasks: [],
    motion_events: [
      { event_id: 's1', sequence: 1, task_id: 't_fc', role: 'fact_checker', event_type: 'task_started', status: 'running', attempt: 1 },
      { event_id: 'to1', sequence: 2, task_id: 't_fc', role: 'fact_checker', event_type: 'task_timed_out', status: 'timed_out', attempt: 1, will_retry: true },
      { event_id: 'r2', sequence: 3, task_id: 't_fc', role: 'fact_checker', event_type: 'task_retried', status: 'running', attempt: 2 },
      { event_id: 'c2', sequence: 4, task_id: 't_fc', role: 'fact_checker', event_type: 'task_completed', status: 'completed', attempt: 2 },
      // Valid node-level agent_handoff carrying same task_id and default attempt=1 (NO backend `accepted` flag)
      {
        event_id: 'ho_valid',
        sequence: 5,
        task_id: 't_fc',
        role: 'fact_checker',
        event_type: 'agent_handoff',
        status: 'completed',
        attempt: 1,
        handoff: { from: 'fact_checker', to: 'retrieval', is_p2p: true, executed: true, should_draw_arc: true },
      },
      // Stale task_completed from attempt 1 must STILL be rejected!
      {
        event_id: 'stale_c1',
        sequence: 6,
        task_id: 't_fc',
        role: 'fact_checker',
        event_type: 'task_completed',
        status: 'completed',
        attempt: 1,
        targets: [{ evidence_id: 'ev_stale', document_id: 'doc_b', page: 9, quote: 'Stale.' }],
      },
    ],
  },
};
const normSynth = mod.normalizeMotionEvents(syntheticRun);
const msSynth = mod.reduceLiveMotionState(normSynth, syntheticRun.live_progress, 'processing');

const stageHost = makeEl('div');
const stage = mod.createInlineLiveMotionStage(stageHost, {});
stage.onLiveRunStart({ id: 'run_35_synth', status: 'processing' }, {});
stage.onLiveRunUpdate(syntheticRun, {});
const handoffPillText = stageHost.querySelector('.inline-live-stage').querySelector('.ils-handoff-arc').textContent;

console.log(JSON.stringify({
  backendAcceptedHandoff: msBackend.acceptedEventIds.has(handoffEid),
  backendLatestId: msBackend.latestAcceptedEvent?.event_id,
  synthAcceptedHandoff: msSynth.acceptedEventIds.has('ho_valid'),
  synthAcceptedStaleTask: msSynth.acceptedEventIds.has('stale_c1'),
  synthLatestId: msSynth.latestAcceptedEvent?.event_id,
  synthLatestEvidence: msSynth.latestEvidenceEvent,
  handoffPillText,
}));
process.exit(0);
"""
    )
    assert data["backendAcceptedHandoff"] is True
    assert data["backendLatestId"] == committed_handoff["event_id"]

    assert data["synthAcceptedHandoff"] is True
    assert data["synthAcceptedStaleTask"] is False
    assert data["synthLatestId"] == "ho_valid"
    assert data["synthLatestEvidence"] is None
    assert "P2P" in data["handoffPillText"]


# ---------------------------------------------------------------------------
# 36. P2: Theatre trace-driven replay banner for A4 Fact-Checker uses strictly
#     per-phase counts (Round 1 without stats must NOT show end-of-run ✓ 1 / ✕ 0)
# ---------------------------------------------------------------------------
def test_36_theatre_replay_a4_banner_uses_per_round_counts_not_end_of_run():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};
const stageRibbonHistory = [];
const origSetText = Object.getOwnPropertyDescriptor(domById.theatreStageStatusText, 'textContent');
Object.defineProperty(domById.theatreStageStatusText, 'textContent', {
  get() { return origSetText.get.call(this); },
  set(v) {
    origSetText.set.call(this, v);
    stageRibbonHistory.push(String(v));
  },
});

const theatre = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const id = preferredDocId || 'doc_a';
    return { pdfDoc: makeFakePdf(id, 10), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' };
  },
  computeExactHighlightRects: ({ pageNo }) => ({
    ribbons: [{ left: 16, top: 30 + pageNo * 5, width: 110, height: 14 }],
    figureRect: null,
    clusterBounds: { left: 16, top: 30 + pageNo * 5, width: 110, height: 14 },
  }),
});

const run = {
  id: 'run_36_theatre_a4',
  status: 'completed',
  document_ids: ['doc_a', 'doc_b'],
  evidence_spans: [
    { id: 'ev_b7', document_id: 'doc_b', doc_name: 'Paper B', page_no: 7, quote: 'Verified metric in Paper B p.7.' },
  ],
  verified_claims: [
    { claim_id: 'c1', claim: 'Paper B verified claim.', evidence_ids: ['ev_b7'] },
  ],
  rejected_claims: [],
  reasoning_trace: [
    // Round 1 Fact-Checker: missing verdict stats
    {
      agent: 'fact_checker',
      action: 'verify_claims',
      round_index: 0,
      live_pdf_snapshot: {
        role: 'fact_checker',
        round_index: 0,
        pages: [],
        targets: [],
        stats: {},
      },
    },
    // Round 2 Fact-Checker: SUPPORT=1, REJECT=0
    {
      agent: 'fact_checker',
      action: 'verify_claims',
      round_index: 1,
      live_pdf_snapshot: {
        role: 'fact_checker',
        round_index: 1,
        document_id: 'doc_b',
        pages: [7],
        targets: [
          { evidence_id: 'ev_b7', document_id: 'doc_b', doc_name: 'Paper B', page: 7, quote: 'Verified metric in Paper B p.7.' },
        ],
        verified_evidence_ids: ['ev_b7'],
        stats: { support_count: 1, reject_count: 0, gap_count: 0 },
      },
    },
  ],
};

(async () => {
  theatre.setVisible(true);
  theatre.openRun(run, meta);
  // Phase 0 fires at 0ms; Phase 1 fires at 880ms
  await new Promise(r => setTimeout(r, 1150));
  const fcBanners = stageRibbonHistory.filter(t => t.includes('Fact-Checker'));
  console.log(JSON.stringify({ fcBanners }));
  process.exit(0);
})();
"""
    )
    banners = data["fcBanners"]
    assert len(banners) >= 2, f"Expected both Round 1 and Round 2 Fact-Checker banners, got: {banners}"
    r1_banner = banners[0]
    r2_banner = banners[1]
    assert "chưa có verdict" in r1_banner, f"Round 1 banner should show no verdict yet: {r1_banner}"
    assert "✓ 1" not in r1_banner, f"Round 1 banner must NOT leak end-of-run SUPPORT=1: {r1_banner}"
    assert "Vòng 2" in r2_banner and "✓ 1 / ✕ 0" in r2_banner, f"Round 2 banner missing step counts: {r2_banner}"


# ---------------------------------------------------------------------------
# 37. Priority 1: Sidecar, Overlay, and Theatre share ONE primary target
#     selection rule (filtering running headers), and Overlay enforces
#     mounted docId + page + renderJobId guards both BEFORE and AFTER render
# ---------------------------------------------------------------------------
def test_37_shared_target_selection_and_overlay_doc_render_guards():
    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + r"""
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};

// 37a: Event has ref[0] = arXiv running header on doc_a p.2, ref[1] = real evidence on doc_b p.3
const evMixed = {
  event_id: 'ev_37_mixed',
  sequence: 2,
  role: 'reader',
  event_type: 'node_completed',
  status: 'completed',
  accepted: true,
  document_id: 'doc_a',
  pages: [2, 3],
  evidence_refs: [
    { evidence_id: 'ev_hdr_a2', document_id: 'doc_a', doc_name: 'Paper A', page: 2, quote: 'arXiv:2401.12345v1 Preprint under review', bbox: [0.08, 0.04, 0.90, 0.09] },
    { evidence_id: 'ev_real_b3', document_id: 'doc_b', doc_name: 'Paper B', page: 3, quote: 'Our proposed hybrid retriever achieves 94.2% F1.', bbox: [0.12, 0.42, 0.84, 0.50] },
  ],
};
const runMixed = {
  id: 'run_37',
  status: 'processing',
  document_ids: ['doc_a', 'doc_b'],
  live_progress: {
    status: 'processing',
    running_tasks: [],
    motion_events: [evMixed],
  },
};

const pickedSidecar = mod.pickLiveSidecarTarget(runMixed, null);
const normMixed = mod.normalizeMotionEvents(runMixed, meta);
const sharedPrimary = typeof mod.selectPrimaryEvidenceTarget === 'function'
  ? mod.selectPrimaryEvidenceTarget(normMixed[0])
  : null;

// Setup controlled page-3 wrapper + Overlay state tracking mounted docId & renderJobId
let mountedDocId = 'doc_b';
let renderJobId = 1;
let slotRendered = true;
const paintedCalls = [];
const pageWraps = {};
for (const p of [1, 2, 3]) {
  const w = makeEl('div');
  w.dataset.page = String(p);
  w.isConnected = true;
  pageWraps[p] = w;
}
domById.pdfPagesStack.querySelector = (sel) => {
  const m = String(sel || '').match(/data-page="(\d+)"/);
  return m ? (pageWraps[Number(m[1])] || null) : null;
};
domById.pdfPagesStack.querySelectorAll = (sel) => (String(sel || '').includes('pdf-page-wrapper') ? [pageWraps[1], pageWraps[2], pageWraps[3]] : []);

const overlay = mod.createPdfAgentOverlay({
  getMountedDocId: () => mountedDocId,
  getRenderJobId: () => renderJobId,
  getPageSlot: (p) => ({
    page: p,
    docId: mountedDocId,
    pageDiv: makeEl('div'),
    wrapper: pageWraps[p],
    textLayer: makeEl('div'),
    viewport: { width: 480, height: 640, scale: 1.0 },
    rendered: slotRendered,
  }),
  computeExactHighlightRects: ({ slot, pageNo, quote, regions }) => {
    paintedCalls.push({ mountedDocAtPaint: mountedDocId, slotDocId: slot?.docId || null, pageNo, quote, regions });
    return {
      ribbons: [{ left: 20, top: 120, width: 160, height: 14 }],
      figureRect: null,
      clusterBounds: { left: 20, top: 120, width: 160, height: 14 },
    };
  },
});

const theatre = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const id = preferredDocId || 'doc_a';
    return { pdfDoc: makeFakePdf(id, 6), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' };
  },
  computeExactHighlightRects: ({ pageNo, quote }) => ({
    ribbons: [{ left: 20, top: 40 + pageNo * 8, width: 120, height: 14 }],
    figureRect: null,
    clusterBounds: { left: 20, top: 40 + pageNo * 8, width: 120, height: 14 },
  }),
});

(async () => {
  // 37a: Overlay mounted on doc_b receives runMixed -> paints doc_b page 3 (matching sidecar!)
  overlay.onLiveRunStart({ id: 'run_37', status: 'processing' });
  overlay.onLiveRunUpdate(runMixed, {});
  await new Promise(r => setTimeout(r, 25));
  const after37a = paintedCalls.slice();

  // Theatre also picks doc_b page 3
  theatre.setVisible(true);
  theatre.onLiveRunStart({ id: 'run_37', status: 'processing', document_ids: ['doc_a', 'doc_b'] }, meta);
  await new Promise(r => setTimeout(r, 20));
  await theatre.onLiveRunUpdate(runMixed, meta);
  await new Promise(r => setTimeout(r, 30));
  const thDbg = theatre.getDebugState();

  // 37b: Overlay mounted on doc_b (which ALSO has page 3) MUST NOT paint doc_a page 3 coordinates!
  mountedDocId = 'doc_b';
  renderJobId = 2;
  const countBefore37b = paintedCalls.length;
  const okWrongDoc = await overlay.paintEvidenceOnPdf(
    { document_id: 'doc_a', page: 3, quote: 'Doc A secret p.3', bbox: [0.1, 0.2, 0.6, 0.3] },
    { roleKey: 'reader', autoScroll: false }
  );
  const countAfter37b = paintedCalls.length;

  // 37c: Overlay mounted on doc_a starts async render(page 3), but mid-render PDF switches to doc_b (renderJobId++).
  // After deferred render resolves, Overlay MUST abort without painting doc_a onto doc_b page 3!
  mountedDocId = 'doc_a';
  renderJobId = 3;
  slotRendered = false;
  let resolveRender = null;
  const deferredRender = () => new Promise((res) => { resolveRender = res; });
  const paintPromise37c = overlay.paintEvidenceOnPdf(
    { document_id: 'doc_a', page: 3, quote: 'Doc A slow render p.3', bbox: [0.1, 0.3, 0.7, 0.4] },
    {
      roleKey: 'reader',
      autoScroll: false,
      ensurePageRendered: async (p) => {
        await deferredRender();
        return {
          page: p,
          docId: mountedDocId,
          pageDiv: makeEl('div'),
          wrapper: pageWraps[p],
          textLayer: makeEl('div'),
          viewport: { width: 480, height: 640, scale: 1.0 },
          rendered: true,
        };
      },
    }
  );
  // Switch mounted doc to doc_b while render is in-flight!
  await new Promise(r => setTimeout(r, 5));
  mountedDocId = 'doc_b';
  renderJobId = 4;
  if (resolveRender) resolveRender();
  const okMidSwitch = await paintPromise37c;
  const countAfter37c = paintedCalls.length;

  console.log(JSON.stringify({
    pickedSidecar: pickedSidecar ? {
      eventId: pickedSidecar.eventId,
      docRef: pickedSidecar.docRef,
      documentId: pickedSidecar.documentId || pickedSidecar.target?.document_id || null,
      page: pickedSidecar.page,
      evidenceId: pickedSidecar.target?.evidence_id || null,
    } : null,
    sharedPrimary: sharedPrimary ? {
      documentId: sharedPrimary.documentId,
      page: sharedPrimary.page,
      evidenceId: sharedPrimary.target?.evidence_id || null,
    } : null,
    after37a,
    theatre37a: {
      mountedDocId: thDbg.mountedDocId,
      currentPage: thDbg.currentPage,
      clusterDocs: Array.from(thDbg.renderedClusters.values()).map(c => c.docId),
      clusterPages: Array.from(thDbg.renderedClusters.values()).map(c => c.pageNo),
    },
    okWrongDoc,
    paintedIn37b: countAfter37b - countBefore37b,
    okMidSwitch,
    paintedIn37c: countAfter37c - countAfter37b,
  }));
  process.exit(0);
})();
"""
    )
    assert data["pickedSidecar"] == {
        "eventId": "ev_37_mixed",
        "docRef": "doc_b",
        "documentId": "doc_b",
        "page": 3,
        "evidenceId": "ev_real_b3",
    }, f"Sidecar picked wrong target (expected doc_b p.3, not arXiv header): {data['pickedSidecar']}"
    assert data["sharedPrimary"] == {"documentId": "doc_b", "page": 3, "evidenceId": "ev_real_b3"}
    assert len(data["after37a"]) == 1
    assert data["after37a"][0]["mountedDocAtPaint"] == "doc_b"
    assert data["after37a"][0]["pageNo"] == 3
    assert "94.2% F1" in data["after37a"][0]["quote"]

    assert data["theatre37a"]["mountedDocId"] == "doc_b"
    assert data["theatre37a"]["currentPage"] == 3
    assert data["theatre37a"]["clusterDocs"] == ["doc_b"]
    assert data["theatre37a"]["clusterPages"] == [3]

    assert data["okWrongDoc"] is False and data["paintedIn37b"] == 0, (
        f"Overlay must NOT paint doc_a coordinates onto mounted doc_b page 3: {data}"
    )
    assert data["okMidSwitch"] is False and data["paintedIn37c"] == 0, (
        f"Overlay must abort after async render when mounted doc/renderJobId changed: {data}"
    )


# ---------------------------------------------------------------------------
# 38. Priority 2 + Full Integration: Two PDFs both with page 3. Brand-new
#     Sidecar + Overlay + Theatre initialized ONLY with post-eviction
#     `runAfter` recover doc_a p.3 accurately, stay idempotent on repeat poll
#     (zero re-scroll / re-paint), preserve timeline fidelity, and still yield
#     to a newer valid location!
# ---------------------------------------------------------------------------
def test_38_midrun_evicted_evidence_recovery_integration_and_idempotent_repoll():
    svc = ResearchRunService()
    run_id = "run_38_midrun_open"
    svc._record_live_progress(
        run_id,
        _build_initial_live_progress(
            run_id,
            "Mid-run viewer recovery test",
            [{"id": "doc_b", "name": "Paper B"}, {"id": "doc_a", "name": "Paper A"}],
        ),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="e38_s1", task_id="t1", role="retrieval", event_type="task_started", status="running", attempt=1),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="e38_to1", task_id="t1", role="retrieval", event_type="task_timed_out", status="timed_out", attempt=1, will_retry=True),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(run_id=run_id, event_id="e38_r2", task_id="t1", role="retrieval", event_type="task_retried", status="running", attempt=2),
    )
    svc._on_live_motion_event(
        run_id,
        build_motion_event(
            run_id=run_id,
            event_id="e38_a2_docA_p3",
            task_id="t1",
            role="retrieval",
            event_type="task_completed",
            status="completed",
            attempt=2,
            document_id="doc_a",
            evidence_refs=[
                {
                    "evidence_id": "ev_a3_win",
                    "document_id": "doc_a",
                    "doc_name": "Paper A",
                    "page": 3,
                    "quote": "Paper A page 3 decisive accuracy 96.4%.",
                    "bbox": [0.12, 0.35, 0.82, 0.44],
                }
            ],
        ),
    )
    # 85 filler events evict e38_a2_docA_p3 from motion_events[-80:]
    for i in range(85):
        svc._on_live_motion_event(
            run_id,
            build_motion_event(run_id=run_id, event_id=f"e38_fill_{i:03d}", task_id=f"tf_{i}", role="reader", event_type="task_started", status="running", attempt=1),
        )
    # Stale attempt-1 completion arrives with doc_b page 3!
    svc._on_live_motion_event(
        run_id,
        build_motion_event(
            run_id=run_id,
            event_id="e38_late_a1_docB_p3",
            task_id="t1",
            role="retrieval",
            event_type="task_completed",
            status="completed",
            attempt=1,
            document_id="doc_b",
            evidence_refs=[
                {
                    "evidence_id": "ev_b3_stale",
                    "document_id": "doc_b",
                    "doc_name": "Paper B",
                    "page": 3,
                    "quote": "Stale Paper B page 3 text.",
                    "bbox": [0.20, 0.60, 0.75, 0.70],
                }
            ],
        ),
    )
    lp_after = svc.get_live_progress(run_id)
    assert lp_after is not None
    assert "e38_a2_docA_p3" not in [e["event_id"] for e in lp_after["motion_events"]]

    # Snapshot with a strictly newer valid location on doc_b page 6 (to prove newer location beats recovered older evidence)
    svc._on_live_motion_event(
        run_id,
        build_motion_event(
            run_id=run_id,
            event_id="e38_newer_loc_b6",
            task_id=None,
            role="reader",
            event_type="node_completed",
            status="completed",
            document_id="doc_b",
            extra={"page": 6, "pages": [6]},
        ),
    )
    lp_with_newer_loc = svc.get_live_progress(run_id)
    assert lp_with_newer_loc is not None

    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + f"\nconst lpAfter = {json.dumps(lp_after)};\n"
        + f"const lpWithNewerLoc = {json.dumps(lp_with_newer_loc)};\n"
        + r"""
const meta = {
  documents: [
    { id: 'doc_b', title: 'Paper B' },
    { id: 'doc_a', title: 'Paper A' },
  ],
};
const runAfter = { id: 'run_38_midrun_open', status: 'processing', document_ids: ['doc_b', 'doc_a'], live_progress: lpAfter };
const runWithNewerLoc = { id: 'run_38_midrun_open', status: 'processing', document_ids: ['doc_b', 'doc_a'], live_progress: lpWithNewerLoc };

// Sidecar + Overlay initialized fresh on doc_b page 1, receiving ONLY runAfter!
let mountedSidecarDoc = 'doc_b';
let sidecarRenderJob = 1;
let sidecarOpenCalls = 0;
let overlayScrollCalls = 0;
const overlayPaints = [];
const pageWraps = {};
for (const p of [1, 2, 3, 4, 5, 6]) {
  const w = makeEl('div');
  w.dataset.page = String(p);
  w.offsetTop = (p - 1) * 650;
  w.isConnected = true;
  pageWraps[p] = w;
}
domById.pdfPagesStack.querySelector = (sel) => {
  const m = String(sel || '').match(/data-page="(\d+)"/);
  return m ? (pageWraps[Number(m[1])] || null) : null;
};
domById.pdfPagesStack.querySelectorAll = (sel) => (String(sel || '').includes('pdf-page-wrapper') ? Object.values(pageWraps) : []);
domById.pdfjsContainer.scrollTo = () => { overlayScrollCalls += 1; };

const overlay = mod.createPdfAgentOverlay({
  getMountedDocId: () => mountedSidecarDoc,
  getRenderJobId: () => sidecarRenderJob,
  getPageSlot: (p) => ({
    page: p,
    docId: mountedSidecarDoc,
    pageDiv: makeEl('div'),
    wrapper: pageWraps[p],
    textLayer: makeEl('div'),
    viewport: { width: 480, height: 640, scale: 1.0 },
    rendered: true,
  }),
  computeExactHighlightRects: ({ slot, pageNo, quote, regions }) => {
    overlayPaints.push({ docId: mountedSidecarDoc, slotDocId: slot?.docId || null, pageNo, quote, regions });
    return {
      ribbons: [{ left: 58, top: 224, width: 336, height: 16 }],
      figureRect: null,
      clusterBounds: { left: 58, top: 224, width: 336, height: 16 },
    };
  },
});

const sidecarSync = typeof mod.createLiveSidecarSyncController === 'function'
  ? mod.createLiveSidecarSyncController({
      resolveDocument: (ref) => {
        const hit = meta.documents.find(d => d.id === ref || d.title === ref);
        return hit || null;
      },
      getMountedDocId: () => mountedSidecarDoc,
      getRenderJobId: () => sidecarRenderJob,
      isPageReady: (docId, pageNo) => mountedSidecarDoc === docId && Boolean(pageWraps[pageNo]),
      openDocument: async (docId, pageNo) => {
        sidecarOpenCalls += 1;
        mountedSidecarDoc = docId;
        sidecarRenderJob += 1;
        return { ok: true, docId, pageNo, renderJobId: sidecarRenderJob };
      },
      onOverlayUpdate: (runObj, opts) => overlay.onLiveRunUpdate(runObj, opts),
    })
  : null;

// Brand-new Theatre initialized directly with runAfter (doc_b is first in meta.documents!)
let theatreHlCalls = 0;
let theatreScrollCalls = 0;
domById.theatrePdfScroll.scrollTo = () => { theatreScrollCalls += 1; };
const theatre = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const id = preferredDocId || 'doc_b';
    return { pdfDoc: makeFakePdf(id, 8), docId: id, docName: id === 'doc_a' ? 'Paper A' : 'Paper B' };
  },
  computeExactHighlightRects: ({ pageNo, quote }) => {
    theatreHlCalls += 1;
    return {
      ribbons: [{ left: 58, top: 224, width: 336, height: 16 }],
      figureRect: null,
      clusterBounds: { left: 58, top: 224, width: 336, height: 16 },
    };
  },
});

// Brand-new Theatre #2 initialized directly with runWithNewerLoc (newer doc_b p.6 must take priority!)
const theatreNewer = mod.createAgentTheatre({
  loadPdfForRun: async (_run, _meta, preferredDocId) => {
    const id = preferredDocId || 'doc_a';
    return { pdfDoc: makeFakePdf(id, 8), docId: id, docName: id === 'doc_a' ? 'Paper A' : 'Paper B' };
  },
  computeExactHighlightRects: ({ pageNo }) => ({
    ribbons: [{ left: 20, top: 40 + pageNo * 5, width: 120, height: 14 }],
    figureRect: null,
    clusterBounds: { left: 20, top: 40 + pageNo * 5, width: 120, height: 14 },
  }),
});

(async () => {
  // First snapshot: brand-new viewers receive runAfter directly (NO runBefore!)
  if (sidecarSync) {
    await sidecarSync.sync(runAfter, {});
  } else {
    overlay.onLiveRunUpdate(runAfter, {});
  }
  await new Promise(r => setTimeout(r, 30));

  theatre.setVisible(true);
  await theatre.onLiveRunUpdate(runAfter, meta);
  await new Promise(r => setTimeout(r, 40));

  const thDbg1 = theatre.getDebugState();
  const afterFirst = {
    sidecarDoc: mountedSidecarDoc,
    sidecarOpenCalls,
    overlayPaints: overlayPaints.slice(),
    overlayScrollCalls,
    theatreDoc: thDbg1.mountedDocId,
    theatrePage: thDbg1.currentPage,
    theatreHlCalls,
    theatreScrollCalls,
    theatreClusters: Array.from(thDbg1.renderedClusters.values()).map(c => ({
      docId: c.docId,
      pageNo: c.pageNo,
      evidenceId: c.evidenceId,
    })),
    feedHasEvictedId: (thDbg1.liveFeedItems || []).some(it => it.eventId === 'e38_a2_docA_p3'),
  };

  // Second snapshot: resend IDENTICAL runAfter -> ZERO redundant open / scroll / paint!
  if (sidecarSync) {
    await sidecarSync.sync(runAfter, {});
  } else {
    overlay.onLiveRunUpdate(runAfter, {});
  }
  await new Promise(r => setTimeout(r, 30));
  await theatre.onLiveRunUpdate(runAfter, meta);
  await new Promise(r => setTimeout(r, 40));

  const afterRepeat = {
    sidecarOpenCalls,
    overlayPaintCount: overlayPaints.length,
    overlayScrollCalls,
    theatreHlCalls,
    theatreScrollCalls,
  };

  // Newer valid location priority check (Theatre + Sidecar must NOT jump back to older evicted evidence)
  const sidecarWithNewerLoc = mod.pickLiveSidecarTarget(runWithNewerLoc, null);
  theatreNewer.setVisible(true);
  await theatreNewer.onLiveRunUpdate(runWithNewerLoc, meta);
  await new Promise(r => setTimeout(r, 40));
  const thNewerDbg = theatreNewer.getDebugState();

  console.log(JSON.stringify({
    hasSidecarSync: Boolean(sidecarSync),
    afterFirst,
    afterRepeat,
    sidecarWithNewerLoc,
    newerLocTheatre: {
      mountedDocId: thNewerDbg.mountedDocId,
      currentPage: thNewerDbg.currentPage,
    },
  }));
  process.exit(0);
})();
"""
    )
    assert data["hasSidecarSync"] is True
    f = data["afterFirst"]
    assert f["sidecarDoc"] == "doc_a"
    assert f["sidecarOpenCalls"] == 1
    assert len(f["overlayPaints"]) == 1, f"Expected Overlay to recover & paint doc_a p.3 mid-run: {f}"
    assert f["overlayPaints"][0]["docId"] == "doc_a"
    assert f["overlayPaints"][0]["pageNo"] == 3
    assert "96.4%" in f["overlayPaints"][0]["quote"]
    assert f["overlayPaints"][0]["regions"] == [{"page": 3, "bbox": [0.12, 0.35, 0.82, 0.44]}]

    assert f["theatreDoc"] == "doc_a", f"Expected Theatre to recover doc_a mid-run: {f}"
    assert f["theatrePage"] == 3
    assert f["theatreClusters"] == [{"docId": "doc_a", "pageNo": 3, "evidenceId": "ev_a3_win"}]
    assert f["feedHasEvictedId"] is False, "Visual recovery must NOT inject synthetic rows into timeline feed"

    r = data["afterRepeat"]
    assert r["sidecarOpenCalls"] == f["sidecarOpenCalls"], "Repeat snapshot must NOT re-open PDF"
    assert r["overlayPaintCount"] == len(f["overlayPaints"]), "Repeat snapshot must NOT re-paint Overlay"
    assert r["overlayScrollCalls"] == f["overlayScrollCalls"], "Repeat snapshot must NOT re-scroll Overlay"
    assert r["theatreHlCalls"] == f["theatreHlCalls"], "Repeat snapshot must NOT re-highlight Theatre"
    assert r["theatreScrollCalls"] == f["theatreScrollCalls"], "Repeat snapshot must NOT re-scroll Theatre"

    assert data["sidecarWithNewerLoc"] is None, f"Sidecar must yield to newer valid location: {data['sidecarWithNewerLoc']}"
    assert data["newerLocTheatre"] == {"mountedDocId": "doc_b", "currentPage": 6}


# ---------------------------------------------------------------------------
# 39. Priority 3: Controlled-Promise tests for Sidecar live sync controller:
#     (a) failed PDF open keeps cursor un-committed & retries on next poll,
#     (b) manual user PDF switch during in-flight open aborts stale load,
#     (c) newer target during in-flight open preempts stale slow load,
#     plus static contract check that app.js wires the controller & user hooks
# ---------------------------------------------------------------------------
def test_39_sidecar_retry_on_load_failure_and_preemption_on_user_or_newer_target():
    app_src = APP_JS.read_text(encoding="utf-8")
    assert "createLiveSidecarSyncController" in app_src, "app.js must use createLiveSidecarSyncController"
    assert "notifyUserDocSwitch" in app_src, "app.js must notify controller on manual user PDF switches"

    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + """
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
    { id: 'doc_c', title: 'Paper C' },
  ],
};
function makeDeferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

const makeEvRun = (id, events) => ({
  id,
  status: 'processing',
  document_ids: ['doc_a', 'doc_b', 'doc_c'],
  live_progress: { status: 'processing', running_tasks: [], motion_events: events },
});

const evDocA3 = {
  event_id: 'ev_39_a3',
  sequence: 2,
  role: 'retrieval',
  event_type: 'node_completed',
  status: 'completed',
  accepted: true,
  document_id: 'doc_a',
  pages: [3],
  evidence_refs: [{ evidence_id: 'ea3', document_id: 'doc_a', doc_name: 'Paper A', page: 3, quote: 'Evidence in Doc A p.3.' }],
};
const evDocB5 = {
  event_id: 'ev_39_b5',
  sequence: 3,
  role: 'reader',
  event_type: 'node_completed',
  status: 'completed',
  accepted: true,
  document_id: 'doc_b',
  pages: [5],
  evidence_refs: [{ evidence_id: 'eb5', document_id: 'doc_b', doc_name: 'Paper B', page: 5, quote: 'Newer evidence in Doc B p.5.' }],
};

(async () => {
  // === 39a: First open of doc_a FAILS -> cursor stays uncommitted -> next poll RETRIES & succeeds ===
  let doc39a = 'doc_b';
  let job39a = 1;
  let attempts39a = 0;
  const painted39a = [];
  const ctrlA = mod.createLiveSidecarSyncController({
    resolveDocument: (ref) => meta.documents.find(d => d.id === ref || d.title === ref) || null,
    getMountedDocId: () => doc39a,
    getRenderJobId: () => job39a,
    isPageReady: (docId, pageNo) => doc39a === docId && pageNo >= 1,
    openDocument: async (docId, pageNo) => {
      attempts39a += 1;
      if (attempts39a === 1) {
        return { ok: false, error: 'Simulated network failure' };
      }
      doc39a = docId;
      job39a += 1;
      return { ok: true, docId, pageNo, renderJobId: job39a };
    },
    onOverlayUpdate: (_run, opts) => {
      if (opts?.syncedTarget && opts.syncedTarget.documentId === doc39a) {
        painted39a.push({ docId: doc39a, eventId: opts.syncedTarget.eventId, page: opts.syncedTarget.page });
      }
    },
  });

  const runA = makeEvRun('run_39a', [evDocA3]);
  await ctrlA.sync(runA, {});
  const afterFail39a = {
    mountedDoc: doc39a,
    attempts: attempts39a,
    cursor: ctrlA.getDebugState().committedCursor,
    paintedCount: painted39a.length,
  };
  await ctrlA.sync(runA, {});
  const afterRetry39a = {
    mountedDoc: doc39a,
    attempts: attempts39a,
    cursor: ctrlA.getDebugState().committedCursor,
    painted: painted39a.slice(),
  };
  // Poll 3 with identical snapshot -> no extra open or paint
  await ctrlA.sync(runA, {});
  const afterThird39a = {
    attempts: attempts39a,
    paintedCount: painted39a.length,
  };

  // === 39b: User manually switches to doc_c while doc_a load is pending -> stale doc_a aborts ===
  let doc39b = 'doc_b';
  let job39b = 1;
  const gate39b = makeDeferred();
  const painted39b = [];
  let staleScrolled39b = false;
  const ctrlB = mod.createLiveSidecarSyncController({
    resolveDocument: (ref) => meta.documents.find(d => d.id === ref || d.title === ref) || null,
    getMountedDocId: () => doc39b,
    getRenderJobId: () => job39b,
    isPageReady: (docId) => doc39b === docId,
    openDocument: async (docId, pageNo) => {
      const startJob = job39b;
      await gate39b.promise;
      if (job39b !== startJob) return { ok: false, preempted: true };
      doc39b = docId;
      job39b += 1;
      staleScrolled39b = true;
      return { ok: true, docId, pageNo, renderJobId: job39b };
    },
    onOverlayUpdate: (_run, opts) => {
      if (opts?.syncedTarget) painted39b.push(opts.syncedTarget.eventId);
    },
  });
  const p39b = ctrlB.sync(makeEvRun('run_39b', [evDocA3]), {});
  await new Promise(r => setTimeout(r, 10));
  // User clicks doc_c manually while doc_a is still loading!
  doc39b = 'doc_c';
  job39b += 1;
  ctrlB.notifyUserDocSwitch('doc_c');
  gate39b.resolve();
  await p39b;
  const res39b = {
    mountedDoc: doc39b,
    staleScrolled: staleScrolled39b,
    painted: painted39b.slice(),
    cursor: ctrlB.getDebugState().committedCursor,
  };

  // === 39c: Newer target evDocB5 arrives while slow evDocA3 is pending -> evDocB5 wins & slow evDocA3 stops ===
  let doc39c = 'doc_c';
  let job39c = 1;
  const gateSlowA = makeDeferred();
  const gateFastB = makeDeferred();
  const painted39c = [];
  const ctrlC = mod.createLiveSidecarSyncController({
    resolveDocument: (ref) => meta.documents.find(d => d.id === ref || d.title === ref) || null,
    getMountedDocId: () => doc39c,
    getRenderJobId: () => job39c,
    isPageReady: (docId) => doc39c === docId,
    openDocument: async (docId, pageNo) => {
      const myJob = ++job39c;
      if (docId === 'doc_a') await gateSlowA.promise;
      else await gateFastB.promise;
      if (myJob !== job39c) return { ok: false, preempted: true };
      doc39c = docId;
      return { ok: true, docId, pageNo, renderJobId: myJob };
    },
    onOverlayUpdate: (_run, opts) => {
      if (opts?.syncedTarget) {
        painted39c.push({ docId: doc39c, eventId: opts.syncedTarget.eventId, page: opts.syncedTarget.page });
      }
    },
  });
  const pSlowA = ctrlC.sync(makeEvRun('run_39c', [evDocA3]), {});
  await new Promise(r => setTimeout(r, 10));
  const pFastB = ctrlC.sync(makeEvRun('run_39c', [evDocA3, evDocB5]), {});
  await new Promise(r => setTimeout(r, 10));
  gateFastB.resolve();
  await pFastB;
  gateSlowA.resolve();
  await pSlowA;
  const res39c = {
    mountedDoc: doc39c,
    cursor: ctrlC.getDebugState().committedCursor,
    painted: painted39c.slice(),
  };

  console.log(JSON.stringify({
    afterFail39a,
    afterRetry39a,
    afterThird39a,
    res39b,
    res39c,
  }));
  process.exit(0);
})();
"""
    )
    assert data["afterFail39a"] == {
        "mountedDoc": "doc_b",
        "attempts": 1,
        "cursor": None,
        "paintedCount": 0,
    }
    assert data["afterRetry39a"]["mountedDoc"] == "doc_a"
    assert data["afterRetry39a"]["attempts"] == 2
    assert data["afterRetry39a"]["cursor"]["eventId"] == "ev_39_a3"
    assert data["afterRetry39a"]["painted"] == [{"docId": "doc_a", "eventId": "ev_39_a3", "page": 3}]
    assert data["afterThird39a"] == {"attempts": 2, "paintedCount": 1}

    assert data["res39b"]["mountedDoc"] == "doc_c"
    assert data["res39b"]["staleScrolled"] is False
    assert data["res39b"]["painted"] == []
    assert data["res39b"]["cursor"] is None

    assert data["res39c"]["mountedDoc"] == "doc_b"
    assert data["res39c"]["cursor"]["eventId"] == "ev_39_b5"
    assert data["res39c"]["painted"] == [{"docId": "doc_b", "eventId": "ev_39_b5", "page": 5}]


# ---------------------------------------------------------------------------
# Reusable real-code Node harness that boots the ACTUAL `app.js` + `agent-motion.js`
# inside a lightweight DOM + controlled PDF.js + controlled fetch sandbox so tests
# verify the true `pollRunStatus -> viewDocumentInSidecar -> renderPdfWithHighlight`
# path and assert on actual displayed PDF ID, page number, title, and iframe src.
# ---------------------------------------------------------------------------
_REAL_APP_JS_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');

function bootRealAppHarness({ motionPath, appPath, documents = [], fetchHandler, pdfGetDocument, pdfRenderTextLayer }) {
  const domById = {};
  function makeStyle() {
    const props = {};
    return new Proxy(props, {
      get(t, k) {
        if (k === 'setProperty') return (n, v) => { t[n] = String(v); };
        if (k === 'removeProperty') return (n) => { delete t[n]; };
        return t[k] ?? '';
      },
      set(t, k, v) { t[k] = v; return true; },
    });
  }
  function makeNode(tag = 'div', id = '') {
    const classes = new Set();
    const attrs = {};
    const node = {
      tagName: String(tag).toUpperCase(),
      id,
      _innerHTML: '',
      _textContent: '',
      _canvasTag: '',
      children: [],
      parentNode: null,
      dataset: {},
      style: makeStyle(),
      value: '',
      href: '',
      src: 'about:blank',
      title: '',
      disabled: false,
      hidden: false,
      checked: false,
      isConnected: true,
      clientWidth: 520,
      clientHeight: 700,
      offsetWidth: 520,
      offsetHeight: 650,
      offsetTop: 0,
      scrollTop: 0,
      scrollHeight: 2000,
      width: 520,
      height: 650,
      get innerHTML() { return this._innerHTML; },
      set innerHTML(v) {
        this._innerHTML = String(v ?? '');
        if (this._innerHTML === '') this.children = [];
      },
      get textContent() {
        if (this._textContent) return this._textContent;
        if (this.children.length > 0) return this.children.map(c => c.textContent || '').join('');
        return '';
      },
      set textContent(v) { this._textContent = String(v ?? ''); },
      get className() { return Array.from(classes).join(' '); },
      set className(v) {
        classes.clear();
        String(v || '').split(/\s+/).filter(Boolean).forEach(c => classes.add(c));
      },
      classList: {
        add: (...cs) => cs.forEach(c => classes.add(c)),
        remove: (...cs) => cs.forEach(c => classes.delete(c)),
        toggle: (c, f) => {
          const on = f === undefined ? !classes.has(c) : Boolean(f);
          if (on) classes.add(c); else classes.delete(c);
          return on;
        },
        contains: (c) => classes.has(c),
      },
      setAttribute: (k, v) => { attrs[k] = String(v); },
      getAttribute: (k) => (k in attrs ? attrs[k] : null),
      removeAttribute: (k) => { delete attrs[k]; },
      addEventListener: () => {},
      removeEventListener: () => {},
      dispatchEvent: () => true,
      focus: () => {},
      blur: () => {},
      click: () => {},
      showModal: () => {},
      close: () => {},
      scrollIntoView: () => {},
      scrollTo: (opts) => {
        if (opts && typeof opts === 'object' && typeof opts.top === 'number') node.scrollTop = opts.top;
      },
      getBoundingClientRect: () => ({ left: 0, top: node.offsetTop, width: node.clientWidth, height: node.clientHeight, right: node.clientWidth, bottom: node.offsetTop + node.clientHeight }),
      getContext: () => ({
        clearRect: () => { node._canvasTag = ''; },
        setTransform: () => {},
        fillRect: () => {},
        drawImage: (src) => {
          if (src && typeof src._canvasTag === 'string') node._canvasTag = src._canvasTag;
        },
        _canvasNode: node,
      }),
      appendChild(child) {
        if (!child) return child;
        if (child._isFragment) {
          const kids = child.children.slice();
          child.children = [];
          for (const k of kids) this.appendChild(k);
          return child;
        }
        if (child.parentNode && Array.isArray(child.parentNode.children)) {
          child.parentNode.children = child.parentNode.children.filter(c => c !== child);
        }
        child.parentNode = this;
        child.offsetTop = this.children.length * 650;
        this.children.push(child);
        return child;
      },
      append(...items) {
        for (const it of items) {
          if (it && typeof it === 'object') this.appendChild(it);
        }
      },
      prepend(child) { this.appendChild(child); },
      insertAdjacentElement: (_pos, el) => el,
      insertAdjacentHTML: () => {},
      remove() {
        if (this.parentNode && Array.isArray(this.parentNode.children)) {
          this.parentNode.children = this.parentNode.children.filter(c => c !== this);
        }
        this.parentNode = null;
      },
      contains(target) {
        if (target === this) return true;
        return this.children.some(c => c && typeof c.contains === 'function' && c.contains(target));
      },
      closest: () => null,
      querySelector(sel) {
        const all = this.querySelectorAll(sel);
        return all.length ? all[0] : null;
      },
      querySelectorAll(sel) {
        const parts = String(sel || '').split(',').map(p => p.trim()).filter(Boolean);
        const out = [];
        const matchesOne = (c, s) => {
          const pageMatch = s.match(/data-page="(\d+)"/);
          if (pageMatch) {
            return String(c.dataset?.page || '') === pageMatch[1] &&
              (!s.includes('pdf-page-wrapper') || c.classList.contains('pdf-page-wrapper'));
          }
          if (s.startsWith('.')) {
            const cls = s.slice(1).split(/[.\s\[:]/)[0];
            return c.classList.contains(cls);
          }
          if (s.startsWith('#')) {
            return c.id === s.slice(1);
          }
          if (/^[a-zA-Z]+$/.test(s)) {
            return c.tagName === s.toUpperCase();
          }
          return false;
        };
        const walk = (n) => {
          for (const c of (n.children || [])) {
            if (!c || typeof c !== 'object') continue;
            if (parts.some(p => matchesOne(c, p))) out.push(c);
            walk(c);
          }
        };
        walk(this);
        return out;
      },
    };
    return node;
  }

  function getEl(id, tag = 'div') {
    if (!domById[id]) domById[id] = makeNode(tag, id);
    return domById[id];
  }

  // Canonical PDF viewer DOM structure matching index.html
  const sidecarEl = getEl('sidecar', 'aside');
  const pdfTabEl = getEl('pdfViewerTab', 'div');
  pdfTabEl.classList.add('active');
  const pdfjsContainer = getEl('pdfjsContainer', 'div');
  const pdfjsToolbar = getEl('pdfjsToolbar', 'div');
  const pdfPagesStack = getEl('pdfPagesStack', 'div');
  const pdfPageWrapper = getEl('pdfPageWrapper', 'div');
  pdfPageWrapper.classList.add('pdf-page-wrapper');
  pdfPageWrapper.dataset.page = '1';
  const pdfCanvas = getEl('pdfCanvas', 'canvas');
  const pdfHighlightLayer = getEl('pdfHighlightLayer', 'div');
  const pdfTextLayer = getEl('pdfTextLayer', 'div');
  pdfPageWrapper.append(pdfCanvas, pdfHighlightLayer, pdfTextLayer);
  pdfPagesStack.appendChild(pdfPageWrapper);
  pdfjsContainer.appendChild(pdfPagesStack);
  const pdfFrame = getEl('pdfFrame', 'iframe');
  pdfFrame.src = 'about:blank';
  getEl('pdfFrameWrapper', 'div').appendChild(pdfFrame);
  getEl('docMdViewer', 'div');
  getEl('sidecarDocTitle', 'div');
  getEl('pdfPageIndicator', 'span');
  getEl('pdfZoomIndicator', 'span');
  getEl('promptInput', 'textarea');
  getEl('sendBtn', 'button');
  getEl('messageFeed', 'div');

  const domReadyCbs = [];
  const docObj = {
    body: makeNode('body', 'body'),
    documentElement: makeNode('html', 'html'),
    readyState: 'complete',
    addEventListener: (ev, cb) => { if (ev === 'DOMContentLoaded') domReadyCbs.push(cb); },
    removeEventListener: () => {},
    getElementById: (id) => getEl(id),
    createElement: (tag) => makeNode(tag),
    createDocumentFragment: () => {
      const f = makeNode('fragment');
      f._isFragment = true;
      return f;
    },
    querySelector: (sel) => {
      if (String(sel).startsWith('#')) return getEl(String(sel).slice(1));
      return pdfPagesStack.querySelector(sel);
    },
    querySelectorAll: (sel) => pdfPagesStack.querySelectorAll(sel),
  };

  const storageMap = new Map();
  const accelSetTimeout = (fn, ms, ...args) => {
    const capped = typeof ms === 'number' && ms >= 50 ? 15 : (ms || 0);
    return setTimeout(fn, capped, ...args);
  };

  const winObj = {
    document: docObj,
    console,
    setTimeout: accelSetTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    requestAnimationFrame: (cb) => setTimeout(() => cb(Date.now()), 0),
    cancelAnimationFrame: (id) => clearTimeout(id),
    performance: { now: () => Date.now() },
    devicePixelRatio: 1,
    innerWidth: 1280,
    innerHeight: 800,
    navigator: { clipboard: { writeText: async () => {} }, userAgent: 'node-test' },
    location: { href: 'http://localhost/', origin: 'http://localhost', pathname: '/', search: '' },
    history: { replaceState: () => {}, pushState: () => {} },
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    matchMedia: () => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} }),
    addEventListener: () => {},
    removeEventListener: () => {},
    Event: class Event { constructor(t) { this.type = t; } },
    CustomEvent: class CustomEvent { constructor(t, o) { this.type = t; this.detail = o?.detail; } },
    URLSearchParams,
    encodeURIComponent,
    decodeURIComponent,
    fetch: async (url, opts) => {
      if (typeof fetchHandler === 'function') {
        return await fetchHandler(String(url), opts);
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
    pdfjsLib: {
      GlobalWorkerOptions: {},
      getDocument: (url) => pdfGetDocument(String(url)),
      renderTextLayer: (params) => {
        if (typeof pdfRenderTextLayer === 'function') {
          return pdfRenderTextLayer(params);
        }
        const items = params?.textContentSource?.items || [];
        if (params?.container && items.length > 0) {
          for (const it of items) {
            const span = docObj.createElement('span');
            span.textContent = String(it?.str || '');
            params.container.appendChild(span);
            if (Array.isArray(params.textDivs)) params.textDivs.push(span);
          }
        }
        return { promise: Promise.resolve(), cancel: () => {} };
      },
    },
  };
  winObj.window = winObj;
  winObj.self = winObj;
  winObj.globalThis = winObj;

  const ctx = vm.createContext(winObj);
  // Load real agent-motion.js into the exact same sandbox context
  const motionSrc = fs.readFileSync(motionPath, 'utf8');
  vm.runInContext(motionSrc, ctx, { filename: 'agent-motion.js' });

  // Load real app.js into the sandbox, replacing ONLY startup `startWorkspace();` with test hook export
  const rawAppSrc = fs.readFileSync(appPath, 'utf8');
  const anchor = '  startWorkspace();\n});';
  const anchorCrLf = '  startWorkspace();\r\n});';
  const hookSnippet = `  window.__TEST_APP_HOOKS = {
    state,
    pollRunStatus,
    viewDocumentInSidecar,
    jumpToPdfPage,
    clearActivePolling,
    getViewerState: () => {
      const stack = document.getElementById("pdfPagesStack");
      const activeSlot = pdfPageSlots.get(currentPdfPage) || null;
      const liveGroups = stack
        ? Array.from(stack.querySelectorAll(".pdf-live-extract-group")).map(g => ({
            docId: g.dataset?.docId || null,
            page: Number(g.dataset?.page || 0),
            evidenceId: g.dataset?.evidenceId || null,
            ribbonCount: g.querySelectorAll(".pdf-live-extract-ribbon").length,
          }))
        : [];
      const citationMatchCount = stack ? stack.querySelectorAll(".pdf-highlight-match").length : 0;
      const citationRegionCount = stack
        ? stack.querySelectorAll(".pdf-text-highlight-ribbon, .pdf-highlight-ribbon, .pdf-region-yellow-box, .pdf-figure-frame").length
        : 0;
      return {
        currentPdfDocId,
        currentPdfPage,
        currentPdfUrl,
        renderedPdfUrl,
        pdfRenderJobCounter,
        selectedDocId: state.selectedDocId,
        hasActiveSidecarSync: Boolean(activeLiveSidecarSync),
        sidecarSyncDebug: activeLiveSidecarSync ? activeLiveSidecarSync.getDebugState() : null,
        renderedPages: Array.from(pdfPageSlots.entries()).filter(([, s]) => s && s.rendered).map(([p]) => p),
        stackDocId: stack?.dataset?.docId || null,
        stackPageCount: stack ? stack.querySelectorAll(".pdf-page-wrapper").length : 0,
        pageIndicator: document.getElementById("pdfPageIndicator")?.textContent || "",
        sidecarTitle: document.getElementById("sidecarDocTitle")?.textContent || "",
        downloadHref: document.getElementById("downloadDocBtn")?.href || "",
        openExternalHref: document.getElementById("openExternalPdfBtn")?.href || "",
        scrollTop: document.getElementById("pdfjsContainer")?.scrollTop ?? 0,
        activeSlotDocId: activeSlot?.docId || null,
        activeSlotRendered: Boolean(activeSlot?.rendered),
        activeSlotCanvasTag: activeSlot?.canvas?._canvasTag || "",
        activeSlotText: activeSlot?.textLayer?.textContent || "",
        highlightedPdfPage,
        citationHighlightCount: citationMatchCount + citationRegionCount,
        liveHighlightGroups: liveGroups,
        iframeSrc: document.getElementById("pdfFrame")?.src || "",
        pdfjsDisplay: document.getElementById("pdfjsContainer")?.style?.display || "",
        iframeWrapperDisplay: document.getElementById("pdfFrameWrapper")?.style?.display || "",
      };
    },
  };
});`;
  let patchedAppSrc = rawAppSrc;
  if (patchedAppSrc.includes(anchorCrLf)) {
    patchedAppSrc = patchedAppSrc.replace(anchorCrLf, hookSnippet);
  } else if (patchedAppSrc.includes(anchor)) {
    patchedAppSrc = patchedAppSrc.replace(anchor, hookSnippet);
  } else {
    throw new Error('Could not locate DOMContentLoaded startWorkspace() anchor in app.js');
  }
  vm.runInContext(patchedAppSrc, ctx, { filename: 'app.js' });
  for (const cb of domReadyCbs) cb();

  const hooks = winObj.__TEST_APP_HOOKS;
  if (!hooks) throw new Error('__TEST_APP_HOOKS not initialized');
  hooks.state.documents = documents.slice();
  return { hooks, domById, winObj, makeNode };
}

function makeFakePdfJsDoc(id, numPages = 8, { onRender = null, pageText = null } = {}) {
  return {
    _id: id,
    numPages,
    getPage: async (p) => ({
      pageNumber: p,
      getViewport: ({ scale = 1 } = {}) => ({
        width: 520 * scale,
        height: 680 * scale,
        scale,
        transform: [scale, 0, 0, -scale, 0, 680 * scale],
      }),
      render: (renderParams) => {
        const markCanvas = () => {
          if (renderParams?.canvasContext?._canvasNode) {
            renderParams.canvasContext._canvasNode._canvasTag = `${id}:p${p}`;
          }
        };
        if (typeof onRender === 'function') {
          return onRender({ docId: id, pageNo: p, renderParams, markCanvas });
        }
        markCanvas();
        return { promise: Promise.resolve(), cancel: () => {} };
      },
      getTextContent: async () => {
        const text = typeof pageText === 'function'
          ? pageText(id, p)
          : `Content of ${id} page ${p}`;
        return {
          items: [{ str: text, width: 220, height: 12, transform: [12, 0, 0, 12, 48, 520] }],
        };
      },
    }),
  };
}
"""


# ---------------------------------------------------------------------------
# 40. Decouple sidecar PDF loading from pollRunStatus() poll schedule +
#     real `pollRunStatus -> viewDocumentInSidecar -> renderPdfWithHighlight`
#     cancel signal verification:
#     (a) Static contract on app.js.
#     (b) Real app.js: keep PDF A p.3 pending -> Poll 2 STILL fires, receives PDF B p.5,
#         and mounts/displays PDF B p.5; when PDF A resolves late, displayed PDF & page
#         remain on PDF B p.5.
#     (c) Real app.js: sidecar displays doc_c p.2 -> Poll 1 starts slow PDF A p.3 ->
#         Poll 2 receives `status: 'cancelled'` -> when PDF A resolves late, sidecar
#         MUST still display doc_c p.2 (NOT jump to doc_a p.3 or fallback iframe!).
#     (d) Sidecar rejection is isolated from poll consecutiveErrors.
# ---------------------------------------------------------------------------
def test_40_poll_loop_decoupled_from_slow_sidecar_pdf_load_and_preempts_stale():
    app_src = APP_JS.read_text(encoding="utf-8")
    poll_start = app_src.index("function pollRunStatus(")
    poll_end = app_src.index("function appendUserMessage(", poll_start)
    poll_src = app_src[poll_start:poll_end]

    assert "await sidecarSync.sync(" not in poll_src, (
        "pollRunStatus() must NOT await sidecarSync.sync(...) — slow PDF loads must not block next poll"
    )
    assert "sidecarSync.sync(data, liveOpts)" in poll_src, (
        "pollRunStatus() must invoke sidecarSync.sync(data, liveOpts)"
    )
    assert ".catch(" in poll_src[poll_src.index("sidecarSync.sync(data, liveOpts)"):poll_src.index("if (pollDecision.awaitingFinalMotion)")], (
        "sidecarSync.sync errors must be caught independently from poll consecutiveErrors"
    )
    assert "clearActivePolling();" in poll_src
    clear_start = app_src.index("function clearActivePolling(")
    clear_end = app_src.index("function clearActiveTimer(", clear_start)
    assert "activeLiveSidecarSync.reset(null)" in app_src[clear_start:clear_end]

    data = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const APP_PATH = {json.dumps(str(APP_JS))};\n"
        + r"""
const docs = [
  { id: 'doc_a', name: 'Paper A.pdf', title: 'Paper A', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_b', name: 'Paper B.pdf', title: 'Paper B', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_c', name: 'Paper C.pdf', title: 'Paper C', has_pdf: true, doc_type: 'pdf' },
];

function makeDeferred() {
  let resolve, reject;
  let settled = false;
  const promise = new Promise((res, rej) => {
    resolve = (v) => { settled = true; res(v); };
    reject = (e) => { settled = true; rej(e); };
  });
  return { promise, resolve, reject, isSettled: () => settled };
}

const evA3 = {
  event_id: 'ev_40_a3',
  sequence: 2,
  role: 'retrieval',
  event_type: 'task_completed',
  status: 'completed',
  document_id: 'doc_a',
  accepted: true,
  evidence_refs: [{
    evidence_id: 'id_40_a3',
    document_id: 'doc_a',
    doc_name: 'Paper A',
    page: 3,
    quote: 'Slow PDF A page 3 evidence quote.',
    bbox: [0.10, 0.25, 0.80, 0.35],
  }],
};
const evB5 = {
  event_id: 'ev_40_b5',
  sequence: 3,
  role: 'reader',
  event_type: 'task_completed',
  status: 'completed',
  document_id: 'doc_b',
  accepted: true,
  evidence_refs: [{
    evidence_id: 'id_40_b5',
    document_id: 'doc_b',
    doc_name: 'Paper B',
    page: 5,
    quote: 'Fast PDF B page 5 evidence quote.',
    bbox: [0.12, 0.40, 0.84, 0.50],
  }],
};

const makeRun = (id, status, events, extra = {}) => ({
  id,
  status,
  document_ids: ['doc_a', 'doc_b', 'doc_c'],
  live_progress: {
    status,
    is_finalized: status === 'completed' || status === 'cancelled' || status === 'failed',
    documents: docs,
    motion_events: events,
    ...extra,
  },
});

(async () => {
  // === 40a (REAL app.js): Slow PDF A stays pending -> Poll 2 fires & displays PDF B p.5 -> A resolves late ===
  const gateSlowA = makeDeferred();
  const pollLog40a = [];
  let pollCount40a = 0;
  const pdfDocA = makeFakePdfJsDoc('doc_a', 8);
  const pdfDocB = makeFakePdfJsDoc('doc_b', 8);
  const pdfDocC = makeFakePdfJsDoc('doc_c', 8);

  const hA = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_40a')) {
        pollCount40a += 1;
        pollLog40a.push({ poll: pollCount40a, gateASettledAtPoll: gateSlowA.isSettled() });
        const payload = pollCount40a === 1
          ? makeRun('run_40a', 'processing', [evA3])
          : makeRun('run_40a', 'processing', [evA3, evB5]);
        return { ok: true, status: 200, json: async () => payload };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) return { promise: gateSlowA.promise };
      if (url.includes('/doc_b/')) return { promise: Promise.resolve(pdfDocB) };
      return { promise: Promise.resolve(pdfDocC) };
    },
  });

  // Start sidecar on doc_c page 2 first
  await hA.hooks.viewDocumentInSidecar('doc_c', { pageNo: 2, isLiveSync: false });
  const cardA = hA.makeNode('div');
  hA.hooks.pollRunStatus('run_40a', cardA, 'compare A and B', Date.now(), null);

  // Wait until at least 2 polls ran and B mounted, WHILE gateSlowA is STILL unsettled
  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (pollCount40a >= 2 && hA.hooks.getViewerState().currentPdfDocId === 'doc_b') break;
  }
  const beforeLateA = {
    pollLog: pollLog40a.slice(0, 2),
    gateASettled: gateSlowA.isSettled(),
    viewer: hA.hooks.getViewerState(),
  };

  // Stop polling & resolve slow A late -> displayed PDF & page MUST remain doc_b p.5!
  hA.hooks.clearActivePolling();
  gateSlowA.resolve(pdfDocA);
  await new Promise(r => setTimeout(r, 40));
  const afterLateA = {
    viewer: hA.hooks.getViewerState(),
  };

  // === 40b (REAL app.js): Sidecar displays doc_c p.2 -> Poll 1 loads slow A p.3 -> Poll 2 receives `cancelled` -> A resolves late ===
  const gateCancelA = makeDeferred();
  let pollCount40b = 0;
  const hB = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_40b')) {
        pollCount40b += 1;
        if (pollCount40b === 1) {
          return { ok: true, status: 200, json: async () => makeRun('run_40b', 'processing', [evA3]) };
        }
        return {
          ok: true,
          status: 200,
          json: async () => makeRun('run_40b', 'cancelled', [
            evA3,
            { event_id: 'ev_40b_cancel', sequence: 3, role: 'supervisor', event_type: 'run_cancelled', status: 'cancelled', accepted: true },
          ], { terminal_event_id: 'ev_40b_cancel' }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) return { promise: gateCancelA.promise };
      return { promise: Promise.resolve(makeFakePdfJsDoc('doc_c', 8)) };
    },
  });

  await hB.hooks.viewDocumentInSidecar('doc_c', { pageNo: 2, isLiveSync: false });
  const initialViewer40b = hB.hooks.getViewerState();
  hB.hooks.pollRunStatus('run_40b', hB.makeNode('div'), 'cancel during slow load', Date.now(), null);

  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (pollCount40b >= 2 && !hB.hooks.getViewerState().hasActiveSidecarSync) break;
  }
  const beforeResolveCancelA = {
    pollCount: pollCount40b,
    gateSettled: gateCancelA.isSettled(),
    viewer: hB.hooks.getViewerState(),
  };

  // Now slow PDF A resolves AFTER run was cancelled -> sidecar MUST remain doc_c page 2!
  gateCancelA.resolve(makeFakePdfJsDoc('doc_a', 8));
  await new Promise(r => setTimeout(r, 50));
  const afterResolveCancelA = {
    viewer: hB.hooks.getViewerState(),
  };

  // === 40c: Isolated sidecar sync error does NOT bump poll consecutiveErrors or stall poll ===
  const mod = require(MOTION_PATH);
  let consecutiveErrors40c = 0;
  const syncErrors40c = [];
  let pollsCompleted40c = 0;
  const sidecarSyncErr = mod.createLiveSidecarSyncController({
    resolveDocument: (ref) => docs.find(d => d.id === ref || d.title === ref) || null,
    getMountedDocId: () => 'doc_a',
    getRenderJobId: () => 1,
    isPageReady: () => true,
    openDocument: async () => ({ ok: true }),
    onOverlayUpdate: () => { throw new Error('simulated sidecar overlay failure'); },
  });
  sidecarSyncErr.reset('run_40c');
  const done40c = makeDeferred();
  async function pollStep40c() {
    pollsCompleted40c += 1;
    try {
      const data = makeRun('run_40c', 'processing', [evA3]);
      consecutiveErrors40c = 0;
      Promise.resolve(sidecarSyncErr.sync(data, {})).catch((err) => {
        syncErrors40c.push(String(err.message || err));
      });
    } catch (_e) {
      consecutiveErrors40c += 1;
    }
    if (pollsCompleted40c < 2) setTimeout(pollStep40c, 10);
    else setTimeout(() => done40c.resolve(), 25);
  }
  pollStep40c();
  await done40c.promise;

  console.log(JSON.stringify({
    beforeLateA,
    afterLateA,
    initialViewer40b,
    beforeResolveCancelA,
    afterResolveCancelA,
    res40c: { pollsCompleted: pollsCompleted40c, consecutiveErrors: consecutiveErrors40c, syncErrors: syncErrors40c },
  }));
  process.exit(0);
})();
"""
    )

    b = data["beforeLateA"]
    assert b["pollLog"] == [
        {"poll": 1, "gateASettledAtPoll": False},
        {"poll": 2, "gateASettledAtPoll": False},
    ], f"Poll 2 must fire while PDF A is still pending: {b}"
    assert b["gateASettled"] is False, "PDF A should still be unresolved when B finishes displaying"
    assert b["viewer"]["currentPdfDocId"] == "doc_b"
    assert b["viewer"]["currentPdfPage"] == 5
    assert b["viewer"]["stackDocId"] == "doc_b"
    assert b["viewer"]["pageIndicator"] == "Trang 5 / 8"
    assert "Paper B" in b["viewer"]["sidecarTitle"]
    assert b["viewer"]["iframeSrc"] == "about:blank"
    assert b["viewer"]["sidecarSyncDebug"]["committedCursor"]["eventId"] == "ev_40_b5"

    a = data["afterLateA"]["viewer"]
    assert a["currentPdfDocId"] == "doc_b", f"Late PDF A resolution must NOT overwrite displayed PDF B: {a}"
    assert a["currentPdfPage"] == 5, f"Late PDF A resolution must NOT overwrite displayed page 5: {a}"
    assert a["stackDocId"] == "doc_b"
    assert a["pageIndicator"] == "Trang 5 / 8"
    assert "Paper B" in a["sidecarTitle"]
    assert a["iframeSrc"] == "about:blank"

    assert data["initialViewer40b"]["currentPdfDocId"] == "doc_c"
    assert data["initialViewer40b"]["currentPdfPage"] == 2
    assert data["beforeResolveCancelA"]["pollCount"] >= 2
    assert data["beforeResolveCancelA"]["gateSettled"] is False
    after_cancel = data["afterResolveCancelA"]["viewer"]
    assert after_cancel["currentPdfDocId"] == "doc_c", f"Cancelled slow PDF A must NOT take over sidecar: {after_cancel}"
    assert after_cancel["currentPdfPage"] == 2, f"Cancelled slow PDF A must NOT change displayed page: {after_cancel}"
    assert after_cancel["stackDocId"] == "doc_c"
    assert after_cancel["pageIndicator"] == "Trang 2 / 8"
    assert "Paper C" in after_cancel["sidecarTitle"]
    assert after_cancel["iframeSrc"] == "about:blank"

    assert data["res40c"]["pollsCompleted"] == 2
    assert data["res40c"]["consecutiveErrors"] == 0
    assert len(data["res40c"]["syncErrors"]) >= 1


# ---------------------------------------------------------------------------
# 41. Uniform newer-valid-location priority across ALL THREE buffer states +
#     real `pollRunStatus -> viewDocumentInSidecar` location-preemption check:
#     (a) in_buffer: A p.3 & location B p.6 both in buffer -> Theatre B p.6, Sidecar & Overlay ignore A.
#     (b) evicted: A p.3 evicted (>80 events), B p.6 in buffer -> same guarantee.
#     (c) both_evicted: A p.3 -> B p.6 -> 86 non-location/non-evidence fillers evict BOTH A and B!
#         Backend snapshot retains `latest_accepted_location_sequence` -> Sidecar, Overlay, and
#         Theatre do NOT resurrect stale A p.3!
#     (d) Real app.js `pollRunStatus -> viewDocumentInSidecar`: sidecar displays doc_c p.2 ->
#         Poll 1 starts slow A p.3 -> Poll 2 sends location-only B p.6 -> A resolves late ->
#         actual displayed PDF & page MUST remain doc_c p.2!
#     (e) Positive control: newer direct evidence AFTER B p.6 still wins in Sidecar & Overlay.
# ---------------------------------------------------------------------------
def test_41_newer_valid_location_beats_older_evidence_both_in_buffer_and_evicted():
    def build_scenario(mode: str):
        svc = ResearchRunService()
        rid = f"run_41_{mode}"
        svc._record_live_progress(
            rid,
            _build_initial_live_progress(
                rid,
                "Compare A page 3 then inspect B page 6",
                [{"id": "doc_a", "name": "Paper A"}, {"id": "doc_b", "name": "Paper B"}],
            ),
        )
        svc._on_live_motion_event(
            rid,
            build_motion_event(
                run_id=rid,
                event_id="ev_41_s1",
                task_id="t1",
                role="retrieval",
                event_type="task_started",
                status="running",
                attempt=1,
            ),
        )
        svc._on_live_motion_event(
            rid,
            build_motion_event(
                run_id=rid,
                event_id="ev_41_a3",
                task_id="t1",
                role="retrieval",
                event_type="task_completed",
                status="completed",
                attempt=1,
                document_id="doc_a",
                evidence_refs=[
                    {
                        "evidence_id": "id_41_a3",
                        "document_id": "doc_a",
                        "doc_name": "Paper A",
                        "page": 3,
                        "quote": "Paper A page 3 accuracy reached 94.8%.",
                        "bbox": [0.12, 0.30, 0.80, 0.40],
                    }
                ],
            ),
        )
        if mode == "evicted":
            for i in range(85):
                svc._on_live_motion_event(
                    rid,
                    build_motion_event(
                        run_id=rid,
                        event_id=f"ev_41_filler_{i}",
                        task_id=f"tf_{i}",
                        role="summarizer",
                        event_type="task_started",
                        status="running",
                        attempt=1,
                    ),
                )
        svc._on_live_motion_event(
            rid,
            build_motion_event(
                run_id=rid,
                event_id="ev_41_loc_b6",
                task_id=None,
                role="reader",
                event_type="node_completed",
                status="completed",
                document_id="doc_b",
                extra={"page": 6, "pages": [6]},
            ),
        )
        if mode == "both_evicted":
            for i in range(86):
                svc._on_live_motion_event(
                    rid,
                    build_motion_event(
                        run_id=rid,
                        event_id=f"ev_41_post_loc_filler_{i}",
                        task_id=f"tpf_{i}",
                        role="summarizer",
                        event_type="task_started",
                        status="running",
                        attempt=1,
                    ),
                )
        lp = svc.get_live_progress(rid)
        assert lp is not None
        return svc, rid, lp

    svc_in, rid_in, lp_in_buffer = build_scenario("in_buffer")
    _svc_ev, _rid_ev, lp_evicted = build_scenario("evicted")
    _svc_both, _rid_both, lp_both_evicted = build_scenario("both_evicted")

    # Verify backend snapshot invariants across all 3 buffer states
    in_ids = [e["event_id"] for e in lp_in_buffer["motion_events"]]
    ev_ids = [e["event_id"] for e in lp_evicted["motion_events"]]
    both_ids = [e["event_id"] for e in lp_both_evicted["motion_events"]]
    assert "ev_41_a3" in in_ids and "ev_41_loc_b6" in in_ids
    assert "ev_41_a3" not in ev_ids and "ev_41_loc_b6" in ev_ids
    assert lp_evicted["latest_accepted_evidence_event"]["event_id"] == "ev_41_a3"
    assert "ev_41_a3" not in both_ids and "ev_41_loc_b6" not in both_ids, (
        "Both evidence A and location B must be evicted past 80-event buffer in both_evicted scenario"
    )
    assert lp_both_evicted["latest_accepted_evidence_event"]["event_id"] == "ev_41_a3"
    assert isinstance(lp_both_evicted.get("latest_accepted_location_sequence"), int)
    assert lp_both_evicted["latest_accepted_location_sequence"] > lp_both_evicted["latest_accepted_evidence_event"]["sequence"]

    # Control snapshot: append strictly newer direct evidence on doc_a page 4 AFTER location B p.6
    svc_in._on_live_motion_event(
        rid_in,
        build_motion_event(
            run_id=rid_in,
            event_id="ev_41_newer_a4",
            task_id="t2",
            role="reader",
            event_type="task_completed",
            status="completed",
            attempt=1,
            document_id="doc_a",
            evidence_refs=[
                {
                    "evidence_id": "id_41_a4",
                    "document_id": "doc_a",
                    "doc_name": "Paper A",
                    "page": 4,
                    "quote": "Newer direct evidence on Paper A page 4.",
                    "bbox": [0.15, 0.45, 0.85, 0.55],
                }
            ],
        ),
    )
    lp_with_newer_ev = svc_in.get_live_progress(rid_in)
    assert lp_with_newer_ev is not None

    data = _run_node(
        f"const mod = require({json.dumps(MOTION_JS)});\n"
        + _LIVE_DOM_SHIM
        + f"\nconst lpInBuffer = {json.dumps(lp_in_buffer)};\n"
        + f"const lpEvicted = {json.dumps(lp_evicted)};\n"
        + f"const lpBothEvicted = {json.dumps(lp_both_evicted)};\n"
        + f"const lpWithNewerEv = {json.dumps(lp_with_newer_ev)};\n"
        + r"""
const meta = {
  documents: [
    { id: 'doc_a', title: 'Paper A' },
    { id: 'doc_b', title: 'Paper B' },
  ],
};

function makeFakePdf(id, numPages = 8) {
  return {
    _id: id,
    numPages,
    getPage: async (p) => ({
      pageNumber: p,
      getViewport: () => ({ width: 520, height: 700 }),
      render: () => ({ promise: Promise.resolve() }),
      getTextContent: async () => ({ items: [] }),
    }),
  };
}

const pageWraps = {};
for (const p of [1, 2, 3, 4, 5, 6, 7, 8]) {
  const w = makeEl('div');
  w.dataset.page = String(p);
  w.offsetTop = (p - 1) * 650;
  w.isConnected = true;
  pageWraps[p] = w;
}
domById.pdfPagesStack.querySelector = (sel) => {
  const m = String(sel || '').match(/data-page="(\d+)"/);
  return m ? (pageWraps[Number(m[1])] || null) : null;
};
domById.pdfPagesStack.querySelectorAll = (sel) => (
  String(sel || '').includes('pdf-page-wrapper') ? Object.values(pageWraps) : []
);

async function runUniformCheck(runId, lp) {
  const runData = { id: runId, status: 'processing', document_ids: ['doc_a', 'doc_b'], live_progress: lp };

  // 1. pickLiveSidecarTarget must return null (must NOT jump back to A p.3)
  const picked = mod.pickLiveSidecarTarget(runData, null);

  // 2. Sidecar controller starting on doc_b must stay on doc_b with 0 opens to doc_a
  let sidecarDoc = 'doc_b';
  const openedDocs = [];
  const overlayPaintsFromCtrl = [];
  const overlayCtrl = mod.createPdfAgentOverlay({
    getMountedDocId: () => sidecarDoc,
    getRenderJobId: () => 1,
    getPageSlot: (p) => ({
      page: p, docId: sidecarDoc, pageDiv: makeEl('div'), wrapper: pageWraps[p],
      textLayer: makeEl('div'), viewport: { width: 480, height: 640, scale: 1.0 }, rendered: true,
    }),
    computeExactHighlightRects: ({ slot, pageNo, quote }) => {
      overlayPaintsFromCtrl.push({ docId: sidecarDoc, slotDocId: slot?.docId || null, pageNo, quote });
      return {
        ribbons: [{ left: 48, top: 210, width: 320, height: 16 }],
        figureRect: null,
        clusterBounds: { left: 48, top: 210, width: 320, height: 16 },
      };
    },
  });
  const ctrl = mod.createLiveSidecarSyncController({
    resolveDocument: (ref) => meta.documents.find(d => d.id === ref || d.title === ref) || null,
    getMountedDocId: () => sidecarDoc,
    getRenderJobId: () => 1,
    isPageReady: (docId) => sidecarDoc === docId,
    openDocument: async (docId, pageNo) => {
      openedDocs.push({ docId, pageNo });
      sidecarDoc = docId;
      return { ok: true, docId, pageNo, renderJobId: 1 };
    },
    onOverlayUpdate: (r, opts) => {
      overlayCtrl.onLiveRunUpdate(r, {
        ensurePageRendered: async (p) => ({
          page: p, docId: sidecarDoc, wrapper: pageWraps[p],
          viewport: { width: 480, height: 640, scale: 1.0 }, rendered: true,
        }),
        ...opts,
      });
    },
  });
  await ctrl.sync(runData, {});
  await new Promise(r => setTimeout(r, 20));

  // 3. Direct Overlay check even when doc_a IS mounted (proves sequence guard itself blocks repainting A!)
  const overlayPaintsOnDocA = [];
  const overlayDocA = mod.createPdfAgentOverlay({
    getMountedDocId: () => 'doc_a',
    getRenderJobId: () => 1,
    getPageSlot: (p) => ({
      page: p, docId: 'doc_a', pageDiv: makeEl('div'), wrapper: pageWraps[p],
      textLayer: makeEl('div'), viewport: { width: 480, height: 640, scale: 1.0 }, rendered: true,
    }),
    computeExactHighlightRects: ({ slot, pageNo, quote }) => {
      overlayPaintsOnDocA.push({ docId: 'doc_a', slotDocId: slot?.docId || null, pageNo, quote });
      return {
        ribbons: [{ left: 48, top: 210, width: 320, height: 16 }],
        figureRect: null,
        clusterBounds: { left: 48, top: 210, width: 320, height: 16 },
      };
    },
  });
  overlayDocA.onLiveRunUpdate(runData, {
    ensurePageRendered: async (p) => ({
      page: p, docId: 'doc_a', wrapper: pageWraps[p],
      viewport: { width: 480, height: 640, scale: 1.0 }, rendered: true,
    }),
  });
  await new Promise(r => setTimeout(r, 20));

  // 4. Theatre check
  const theatre = mod.createAgentTheatre({
    getActivePdfDoc: () => ({ pdfDoc: makeFakePdf('doc_b', 8), docId: 'doc_b', docName: 'Paper B' }),
    loadPdfForRun: async (_run, _meta, preferredDocId) => {
      const id = preferredDocId || 'doc_b';
      return { pdfDoc: makeFakePdf(id, 8), docId: id, docName: id === 'doc_a' ? 'Paper A' : 'Paper B' };
    },
    computeExactHighlightRects: ({ pageNo }) => ({
      ribbons: [{ left: 20, top: 40 + pageNo * 5, width: 120, height: 14 }],
      figureRect: null,
      clusterBounds: { left: 20, top: 40 + pageNo * 5, width: 120, height: 14 },
    }),
  });
  theatre.setVisible(true);
  await theatre.onLiveRunUpdate(runData, meta);
  await new Promise(r => setTimeout(r, 35));
  const thDbg = theatre.getDebugState();

  return {
    picked,
    sidecarDoc,
    openedDocs,
    sidecarCursor: ctrl.getDebugState().committedCursor,
    overlayPaintsFromCtrl,
    overlayPaintsOnDocA,
    theatreDoc: thDbg.mountedDocId,
    theatrePage: thDbg.currentPage,
    theatreClusterIds: Array.from(thDbg.renderedClusters.values()).map(c => c.evidenceId),
  };
}

(async () => {
  const resInBuffer = await runUniformCheck('run_41_in_buffer', lpInBuffer);
  const resEvicted = await runUniformCheck('run_41_evicted', lpEvicted);
  const resBothEvicted = await runUniformCheck('run_41_both_evicted', lpBothEvicted);

  // Positive control — newer direct evidence AFTER B p.6 is selected by Sidecar and painted by Overlay
  const runNewerEv = { id: 'run_41_newer_ev', status: 'processing', document_ids: ['doc_a', 'doc_b'], live_progress: lpWithNewerEv };
  const pickedNewer = mod.pickLiveSidecarTarget(runNewerEv, null);
  const paintsNewer = [];
  const overlayNewer = mod.createPdfAgentOverlay({
    getMountedDocId: () => 'doc_a',
    getRenderJobId: () => 1,
    getPageSlot: (p) => ({
      page: p, docId: 'doc_a', pageDiv: makeEl('div'), wrapper: pageWraps[p],
      textLayer: makeEl('div'), viewport: { width: 480, height: 640, scale: 1.0 }, rendered: true,
    }),
    computeExactHighlightRects: ({ slot, pageNo, quote }) => {
      paintsNewer.push({ docId: 'doc_a', slotDocId: slot?.docId || null, pageNo, quote });
      return {
        ribbons: [{ left: 48, top: 210, width: 320, height: 16 }],
        figureRect: null,
        clusterBounds: { left: 48, top: 210, width: 320, height: 16 },
      };
    },
  });
  overlayNewer.onLiveRunUpdate(runNewerEv, {
    ensurePageRendered: async (p) => ({
      page: p, docId: 'doc_a', wrapper: pageWraps[p],
      viewport: { width: 480, height: 640, scale: 1.0 }, rendered: true,
    }),
  });
  await new Promise(r => setTimeout(r, 20));

  console.log(JSON.stringify({
    resInBuffer,
    resEvicted,
    resBothEvicted,
    resControl: {
      pickedEventId: pickedNewer?.eventId || null,
      pickedDocId: pickedNewer?.documentId || null,
      pickedPage: pickedNewer?.page || null,
      paintsNewer,
    },
  }));
  process.exit(0);
})();
"""
    )

    for label in ("resInBuffer", "resEvicted"):
        r = data[label]
        assert r["picked"] is None, f"{label}: Sidecar must NOT jump back to A p.3: {r}"
        assert r["sidecarDoc"] == "doc_b", f"{label}: Sidecar must stay on doc_b: {r}"
        assert r["openedDocs"] == [], f"{label}: Sidecar must NOT open doc_a: {r}"
        assert r["sidecarCursor"] is None
        assert r["overlayPaintsFromCtrl"] == [], f"{label}: Overlay must NOT paint A p.3 via controller: {r}"
        assert r["overlayPaintsOnDocA"] == [], f"{label}: Overlay must NOT paint A p.3 even when doc_a mounted: {r}"
        assert r["theatreDoc"] == "doc_b", f"{label}: Theatre must open doc_b: {r}"
        assert r["theatrePage"] == 6, f"{label}: Theatre must open page 6: {r}"

    rb = data["resBothEvicted"]
    assert rb["picked"] is None, f"both_evicted: Sidecar must NOT resurrect A p.3 after B rolled out: {rb}"
    assert rb["sidecarDoc"] == "doc_b", f"both_evicted: Sidecar must stay on doc_b: {rb}"
    assert rb["openedDocs"] == [], f"both_evicted: Sidecar must NOT open doc_a: {rb}"
    assert rb["sidecarCursor"] is None
    assert rb["overlayPaintsFromCtrl"] == [], f"both_evicted: Overlay must NOT repaint A p.3 via controller: {rb}"
    assert rb["overlayPaintsOnDocA"] == [], f"both_evicted: Overlay must NOT repaint A p.3 even on doc_a: {rb}"
    assert rb["theatreDoc"] == "doc_b", f"both_evicted: Theatre must NOT resurrect doc_a: {rb}"
    assert "id_41_a3" not in rb["theatreClusterIds"], f"both_evicted: Theatre must NOT repaint stale A cluster: {rb}"

    ctrl = data["resControl"]
    assert ctrl["pickedEventId"] == "ev_41_newer_a4"
    assert ctrl["pickedDocId"] == "doc_a"
    assert ctrl["pickedPage"] == 4
    assert len(ctrl["paintsNewer"]) == 1
    assert ctrl["paintsNewer"][0]["docId"] == "doc_a"
    assert ctrl["paintsNewer"][0]["pageNo"] == 4

    # 41d (REAL app.js `pollRunStatus -> viewDocumentInSidecar -> renderPdfWithHighlight`):
    # Sidecar starts displaying doc_c page 2 -> Poll 1 starts slow load of doc_a page 3 ->
    # Poll 2 delivers location-only doc_b page 6 -> slow doc_a resolves late ->
    # actual displayed PDF & page MUST remain doc_c page 2 (never jump to doc_a page 3!).
    real_preempt = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const APP_PATH = {json.dumps(str(APP_JS))};\n"
        + f"const lpInBuffer = {json.dumps(lp_in_buffer)};\n"
        + r"""
const docs = [
  { id: 'doc_a', name: 'Paper A.pdf', title: 'Paper A', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_b', name: 'Paper B.pdf', title: 'Paper B', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_c', name: 'Paper C.pdf', title: 'Paper C', has_pdf: true, doc_type: 'pdf' },
];
let resolveSlowA;
let settledA = false;
const slowAPromise = new Promise((res) => {
  resolveSlowA = (v) => { settledA = true; res(v); };
});
let pollNum = 0;
const onlyEvALp = {
  ...lpInBuffer,
  latest_accepted_location_sequence: null,
  motion_events: lpInBuffer.motion_events.filter(e => e.event_id !== 'ev_41_loc_b6'),
};

const h = bootRealAppHarness({
  motionPath: MOTION_PATH,
  appPath: APP_PATH,
  documents: docs,
  fetchHandler: async (url) => {
    if (url.includes('/api/runs/run_41_real_preempt')) {
      pollNum += 1;
      const lp = pollNum === 1 ? onlyEvALp : lpInBuffer;
      return {
        ok: true,
        status: 200,
        json: async () => ({
          id: 'run_41_real_preempt',
          status: 'processing',
          document_ids: ['doc_a', 'doc_b', 'doc_c'],
          live_progress: lp,
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
  },
  pdfGetDocument: (url) => {
    if (url.includes('/doc_a/')) return { promise: slowAPromise };
    return { promise: Promise.resolve(makeFakePdfJsDoc('doc_c', 8)) };
  },
});

(async () => {
  await h.hooks.viewDocumentInSidecar('doc_c', { pageNo: 2, isLiveSync: false });
  const beforePoll = h.hooks.getViewerState();
  h.hooks.pollRunStatus('run_41_real_preempt', h.makeNode('div'), 'location preempts slow A', Date.now(), null);

  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (pollNum >= 2 && !h.hooks.getViewerState().sidecarSyncDebug?.hasInFlight) break;
  }
  const afterPoll2BeforeResolve = {
    pollNum,
    settledA,
    viewer: h.hooks.getViewerState(),
  };

  // Stop polling & resolve slow PDF A late -> sidecar MUST remain doc_c page 2!
  h.hooks.clearActivePolling();
  resolveSlowA(makeFakePdfJsDoc('doc_a', 8));
  await new Promise(r => setTimeout(r, 50));
  const afterResolveLateA = h.hooks.getViewerState();

  console.log(JSON.stringify({ beforePoll, afterPoll2BeforeResolve, afterResolveLateA }));
  process.exit(0);
})();
"""
    )
    assert real_preempt["beforePoll"]["currentPdfDocId"] == "doc_c"
    assert real_preempt["beforePoll"]["currentPdfPage"] == 2
    assert real_preempt["afterPoll2BeforeResolve"]["pollNum"] >= 2
    assert real_preempt["afterPoll2BeforeResolve"]["settledA"] is False
    after_late = real_preempt["afterResolveLateA"]
    assert after_late["currentPdfDocId"] == "doc_c", f"Preempted slow PDF A must NOT take over sidecar: {after_late}"
    assert after_late["currentPdfPage"] == 2, f"Preempted slow PDF A must NOT change displayed page: {after_late}"
    assert after_late["stackDocId"] == "doc_c"
    assert after_late["pageIndicator"] == "Trang 2 / 8"
    assert "Paper C" in after_late["sidecarTitle"]
    assert after_late["iframeSrc"] == "about:blank"


# ---------------------------------------------------------------------------
# 42. P2 (REAL app.js `pollRunStatus -> viewDocumentInSidecar -> getOrLoadPdfDocument`):
#     (a) When no evidence has arrived yet and the default initial PDF is still loading,
#         3 consecutive early polls MUST reuse the single `inFlight` load (1 getDocument call,
#         not 3!) and mount doc_a page 1 cleanly once it resolves.
#     (b) When the initial default PDF load fails (rejects), `inFlight` is cleared without
#         clobbering into an iframe so the next poll retries and mounts doc_a page 1.
# ---------------------------------------------------------------------------
def test_42_default_initial_pdf_load_deduplicated_across_early_polls_and_retries_on_error():
    data = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const APP_PATH = {json.dumps(str(APP_JS))};\n"
        + r"""
const docs = [
  { id: 'doc_a', name: 'Paper A.pdf', title: 'Paper A', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_b', name: 'Paper B.pdf', title: 'Paper B', has_pdf: true, doc_type: 'pdf' },
];
const earlyRun = (id) => ({
  id,
  status: 'processing',
  document_ids: ['doc_a', 'doc_b'],
  live_progress: {
    status: 'processing',
    is_finalized: false,
    documents: docs,
    motion_events: [
      { event_id: `${id}_start`, sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', accepted: true },
    ],
  },
});

(async () => {
  // === 42a: 3 early polls while default PDF A is loading -> ONLY 1 getDocument call ===
  let resolveInitA;
  let settledInitA = false;
  const initAPromise = new Promise((res) => {
    resolveInitA = (v) => { settledInitA = true; res(v); };
  });
  let getDocCalls42a = 0;
  let pollCount42a = 0;

  const hA = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_42a')) {
        pollCount42a += 1;
        return { ok: true, status: 200, json: async () => earlyRun('run_42a') };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) {
        getDocCalls42a += 1;
        return { promise: initAPromise };
      }
      return { promise: Promise.resolve(makeFakePdfJsDoc('doc_b', 8)) };
    },
  });

  hA.hooks.pollRunStatus('run_42a', hA.makeNode('div'), 'early default pdf dedup', Date.now(), null);
  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (pollCount42a >= 3) break;
  }
  const during3Polls = {
    pollCount: pollCount42a,
    getDocCalls: getDocCalls42a,
    settledInitA,
    viewer: hA.hooks.getViewerState(),
  };

  // Resolve the single default PDF load -> mounts doc_a page 1 with single render job!
  resolveInitA(makeFakePdfJsDoc('doc_a', 8));
  for (let i = 0; i < 30; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (hA.hooks.getViewerState().currentPdfDocId === 'doc_a') break;
  }
  const afterResolve42a = {
    getDocCalls: getDocCalls42a,
    viewer: hA.hooks.getViewerState(),
  };
  hA.hooks.clearActivePolling();

  // === 42b: Initial default PDF load fails on attempt 1 -> inFlight clears -> next poll retries & succeeds ===
  let getDocCalls42b = 0;
  let pollCount42b = 0;
  let rejectAttempt1;
  const attempt1Promise = new Promise((_res, rej) => { rejectAttempt1 = rej; });

  const hB = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_42b')) {
        pollCount42b += 1;
        return { ok: true, status: 200, json: async () => earlyRun('run_42b') };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) {
        getDocCalls42b += 1;
        if (getDocCalls42b === 1) return { promise: attempt1Promise };
        return { promise: Promise.resolve(makeFakePdfJsDoc('doc_a', 8)) };
      }
      return { promise: Promise.resolve(makeFakePdfJsDoc('doc_b', 8)) };
    },
  });

  hB.hooks.pollRunStatus('run_42b', hB.makeNode('div'), 'retry default pdf on error', Date.now(), null);
  for (let i = 0; i < 30; i++) {
    await new Promise(r => setTimeout(r, 10));
    if (getDocCalls42b >= 1) break;
  }
  rejectAttempt1(new Error('transient network error'));
  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (hB.hooks.getViewerState().currentPdfDocId === 'doc_a') break;
  }
  const afterRetry42b = {
    pollCount: pollCount42b,
    getDocCalls: getDocCalls42b,
    viewer: hB.hooks.getViewerState(),
  };
  hB.hooks.clearActivePolling();

  console.log(JSON.stringify({ during3Polls, afterResolve42a, afterRetry42b }));
  process.exit(0);
})();
"""
    )

    d3 = data["during3Polls"]
    assert d3["pollCount"] >= 3, f"Expected at least 3 early polls while default PDF pending: {d3}"
    assert d3["settledInitA"] is False
    assert d3["getDocCalls"] == 1, f"3 early polls must share 1 default PDF load, got {d3['getDocCalls']}: {d3}"
    assert d3["viewer"]["sidecarSyncDebug"]["hasInFlight"] is True
    assert d3["viewer"]["sidecarSyncDebug"]["inFlightKind"] == "initial"
    assert d3["viewer"]["sidecarSyncDebug"]["inFlightDocId"] == "doc_a"

    a42 = data["afterResolve42a"]
    assert a42["getDocCalls"] == 1
    assert a42["viewer"]["currentPdfDocId"] == "doc_a"
    assert a42["viewer"]["currentPdfPage"] == 1
    assert a42["viewer"]["stackDocId"] == "doc_a"
    assert a42["viewer"]["pageIndicator"] == "Trang 1 / 8"
    assert a42["viewer"]["pdfRenderJobCounter"] == 1
    assert a42["viewer"]["iframeSrc"] == "about:blank"

    b42 = data["afterRetry42b"]
    assert b42["getDocCalls"] == 2, f"Expected retry after attempt 1 failed: {b42}"
    assert b42["viewer"]["currentPdfDocId"] == "doc_a"
    assert b42["viewer"]["currentPdfPage"] == 1
    assert b42["viewer"]["stackDocId"] == "doc_a"
    assert b42["viewer"]["pageIndicator"] == "Trang 1 / 8"
    assert b42["viewer"]["iframeSrc"] == "about:blank"


# ---------------------------------------------------------------------------
# Repro P1 & Row 1 (must FAIL on 87e8c11, PASS after P1 fix):
# Viewing doc_c page 2 (with highlight) -> hold doc_a page 3 inside:
#   (1a) page.render() -> run ends (cancelled) -> resolve late
#   (1b) page.render() -> run ends (completed) -> resolve late
#   (1c) renderTextLayer() -> run ends (cancelled) -> resolve late
#   (1d) page.render() & renderTextLayer() -> location-only event at doc_b -> resolve late
# In every variant, doc_c page 2 MUST stay intact throughout (content, title,
# page indicator, download href, scrollTop, highlight, cursor) and lazy loading
# must only render target page 3 of doc_a while staging.
# ---------------------------------------------------------------------------
def test_40_p1_repro_cancel_during_page_render_keeps_previous_pdf():
    data = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const APP_PATH = {json.dumps(str(APP_JS))};\n"
        + r"""
const docs = [
  { id: 'doc_a', name: 'Paper A.pdf', title: 'Paper A', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_b', name: 'Paper B.pdf', title: 'Paper B', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_c', name: 'Paper C.pdf', title: 'Paper C', has_pdf: true, doc_type: 'pdf' },
];

function makeDeferred() {
  let resolve, reject;
  let settled = false;
  const promise = new Promise((res, rej) => {
    resolve = (v) => { settled = true; res(v); };
    reject = (e) => { settled = true; rej(e); };
  });
  return { promise, resolve, reject, isSettled: () => settled };
}

const evA3 = {
  event_id: 'ev_repro_p1_a3',
  sequence: 2,
  role: 'retrieval',
  event_type: 'task_completed',
  status: 'completed',
  document_id: 'doc_a',
  accepted: true,
  evidence_refs: [{
    evidence_id: 'id_repro_p1_a3',
    document_id: 'doc_a',
    doc_name: 'Paper A',
    page: 3,
    quote: 'Content of doc_a page 3',
    bbox: [0.10, 0.25, 0.80, 0.35],
  }],
};

const evLocB6 = {
  event_id: 'ev_repro_p1_loc_b6',
  sequence: 3,
  role: 'reader',
  event_type: 'node_completed',
  status: 'completed',
  document_id: 'doc_b',
  accepted: true,
  location_ref: { document_id: 'doc_b', doc_name: 'Paper B', page: 6 },
};

async function runP1CancelScenario({ runId, pauseAt, cancelBy }) {
  const gate = makeDeferred();
  let paused = false;
  let cancelCalled = false;
  let switchPoll = false;
  let pollNum = 0;
  const docARenderedPages = [];

  const pdfDocA = makeFakePdfJsDoc('doc_a', 8, {
    onRender: ({ pageNo, markCanvas }) => {
      docARenderedPages.push(pageNo);
      if (pauseAt === 'render' && pageNo === 3) {
        paused = true;
        return {
          promise: gate.promise.then(() => { markCanvas(); }),
          cancel: () => { cancelCalled = true; },
        };
      }
      markCanvas();
      return { promise: Promise.resolve(), cancel: () => {} };
    },
  });
  const pdfDocC = makeFakePdfJsDoc('doc_c', 8);

  const h = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes(`/api/runs/${runId}`)) {
        pollNum += 1;
        if (!switchPoll) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              id: runId,
              status: 'processing',
              document_ids: ['doc_a', 'doc_b', 'doc_c'],
              live_progress: { status: 'processing', is_finalized: false, documents: docs, motion_events: [evA3] },
            }),
          };
        }
        if (cancelBy === 'location_b') {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              id: runId,
              status: 'processing',
              document_ids: ['doc_a', 'doc_b', 'doc_c'],
              live_progress: {
                status: 'processing',
                is_finalized: false,
                documents: docs,
                latest_accepted_location_sequence: 3,
                motion_events: [evA3, evLocB6],
              },
            }),
          };
        }
        const termStatus = cancelBy === 'completed' ? 'completed' : 'cancelled';
        const termType = cancelBy === 'completed' ? 'run_completed' : 'run_cancelled';
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: runId,
            status: termStatus,
            document_ids: ['doc_a', 'doc_b', 'doc_c'],
            report: termStatus === 'completed' ? 'Final report text.' : '',
            result: termStatus === 'completed' ? {
              evidence: [{ document_id: 'doc_a', doc_name: 'Paper A', page: 3, quote: 'Content of doc_a page 3', bbox: [0.10, 0.25, 0.80, 0.35] }],
            } : undefined,
            live_progress: {
              status: termStatus,
              is_finalized: true,
              terminal_event_id: `${runId}_term`,
              documents: docs,
              motion_events: [
                evA3,
                { event_id: `${runId}_term`, sequence: 3, role: 'supervisor', event_type: termType, status: termStatus, accepted: true },
              ],
            },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) return { promise: Promise.resolve(pdfDocA) };
      return { promise: Promise.resolve(pdfDocC) };
    },
    pdfRenderTextLayer: (params) => {
      const items = params?.textContentSource?.items || [];
      const firstText = String(items[0]?.str || '');
      const appendSpans = () => {
        if (params?.container && items.length > 0) {
          for (const it of items) {
            const span = h.winObj.document.createElement('span');
            span.textContent = String(it?.str || '');
            params.container.appendChild(span);
            if (Array.isArray(params.textDivs)) params.textDivs.push(span);
          }
        }
      };
      if (pauseAt === 'textLayer' && firstText.includes('doc_a page 3')) {
        paused = true;
        return {
          promise: gate.promise.then(() => { appendSpans(); }),
          cancel: () => { cancelCalled = true; },
        };
      }
      appendSpans();
      return { promise: Promise.resolve(), cancel: () => {} };
    },
  });

  await h.hooks.viewDocumentInSidecar('doc_c', { pageNo: 2, isLiveSync: false });
  await h.hooks.jumpToPdfPage(2, 'doc_c', 'Content of doc_c page 2', { exactDocument: true });
  const baseline = h.hooks.getViewerState();

  h.hooks.pollRunStatus(runId, h.makeNode('div'), `p1 ${pauseAt} ${cancelBy}`, Date.now(), null);
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 10));
    if (paused) break;
  }
  const whileWaiting = h.hooks.getViewerState();
  const stagedPagesWhileWaiting = docARenderedPages.slice();

  switchPoll = true;
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 15));
    const st = h.hooks.getViewerState();
    if (cancelBy === 'location_b') {
      if (pollNum >= 2 && !st.sidecarSyncDebug?.hasInFlight) break;
    } else if (!st.hasActiveSidecarSync) {
      break;
    }
  }
  const afterTriggerBeforeLateResolve = h.hooks.getViewerState();
  h.hooks.clearActivePolling();

  // Resolve paused PDF.js task late even after cancel()
  gate.resolve();
  await new Promise(r => setTimeout(r, 50));
  const afterLateResolve = h.hooks.getViewerState();

  return {
    paused,
    cancelCalled,
    stagedPagesWhileWaiting,
    baseline,
    whileWaiting,
    afterTriggerBeforeLateResolve,
    afterLateResolve,
  };
}

(async () => {
  const renderCancelled = await runP1CancelScenario({ runId: 'run_p1_render_cancel', pauseAt: 'render', cancelBy: 'cancelled' });
  const renderCompleted = await runP1CancelScenario({ runId: 'run_p1_render_done', pauseAt: 'render', cancelBy: 'completed' });
  const textLayerCancelled = await runP1CancelScenario({ runId: 'run_p1_text_cancel', pauseAt: 'textLayer', cancelBy: 'cancelled' });
  const renderLocationB = await runP1CancelScenario({ runId: 'run_p1_render_locb', pauseAt: 'render', cancelBy: 'location_b' });
  const textLayerLocationB = await runP1CancelScenario({ runId: 'run_p1_text_locb', pauseAt: 'textLayer', cancelBy: 'location_b' });

  console.log(JSON.stringify({
    renderCancelled,
    renderCompleted,
    textLayerCancelled,
    renderLocationB,
    textLayerLocationB,
  }));
  process.exit(0);
})();
"""
    )

    for label, sc in data.items():
        assert sc["paused"] is True, f"{label}: failed to pause at target step"
        assert sc["cancelCalled"] is True, f"{label}: cancel() should be called on active PDF.js task"
        assert sc["stagedPagesWhileWaiting"] == [3], (
            f"{label}: lazy loading must only stage target page 3 of doc_a, got {sc['stagedPagesWhileWaiting']}"
        )
        base = sc["baseline"]
        assert base["currentPdfDocId"] == "doc_c"
        assert base["currentPdfPage"] == 2
        assert base["activeSlotCanvasTag"] == "doc_c:p2"
        assert "Content of doc_c page 2" in base["activeSlotText"]
        assert base["citationHighlightCount"] >= 1

        for phase_name in ("whileWaiting", "afterTriggerBeforeLateResolve", "afterLateResolve"):
            st = sc[phase_name]
            assert st["currentPdfDocId"] == "doc_c", f"{label}.{phase_name}: must stay on doc_c: {st}"
            assert st["stackDocId"] == "doc_c", f"{label}.{phase_name}: stack must stay doc_c: {st}"
            assert st["currentPdfPage"] == 2, f"{label}.{phase_name}: page must stay 2: {st}"
            assert st["pageIndicator"] == "Trang 2 / 8", f"{label}.{phase_name}: indicator mismatch: {st}"
            assert "Paper C" in st["sidecarTitle"], f"{label}.{phase_name}: title mismatch: {st}"
            assert "/doc_c/file" in st["downloadHref"], f"{label}.{phase_name}: downloadHref mismatch: {st}"
            assert st["scrollTop"] == base["scrollTop"], f"{label}.{phase_name}: scrollTop shifted: {st}"
            assert st["activeSlotCanvasTag"] == "doc_c:p2", f"{label}.{phase_name}: canvas content changed: {st}"
            assert "Content of doc_c page 2" in st["activeSlotText"], f"{label}.{phase_name}: textLayer changed: {st}"
            assert st["citationHighlightCount"] >= 1, f"{label}.{phase_name}: doc_c highlight lost: {st}"
            assert all(g["docId"] != "doc_a" for g in st["liveHighlightGroups"]), (
                f"{label}.{phase_name}: doc_a highlight leaked: {st}"
            )
            if st["sidecarSyncDebug"]:
                assert st["sidecarSyncDebug"]["committedCursor"] is None, (
                    f"{label}.{phase_name}: cursor must not advance to cancelled doc_a: {st}"
                )


# ---------------------------------------------------------------------------
# P1 Rows 2 & 3 (REAL app.js):
#   (2a) Hold A p.3 at page.render() -> send evidence B p.5 -> resolve A late -> B p.5 untouched.
#   (2b) Hold A p.3 at renderTextLayer() -> send evidence B p.5 -> resolve A late -> B p.5 untouched.
#   (2c) Hold A p.3 at page.render() & renderTextLayer() -> user opens B p.5 manually -> resolve A late -> B p.5 untouched.
#   (3a) page.render() of A p.3 fails once -> keeps C p.2 + old cursor + C highlight -> next poll retries & succeeds
#        with atomic swap to A p.3 and right evidence highlight.
#   (3b) renderTextLayer() of A p.3 fails once -> keeps C p.2 + old cursor -> next poll retries & succeeds.
# ---------------------------------------------------------------------------
def test_40_p1_preempt_by_new_evidence_or_user_switch_and_render_error_retry():
    data = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const APP_PATH = {json.dumps(str(APP_JS))};\n"
        + r"""
const docs = [
  { id: 'doc_a', name: 'Paper A.pdf', title: 'Paper A', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_b', name: 'Paper B.pdf', title: 'Paper B', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_c', name: 'Paper C.pdf', title: 'Paper C', has_pdf: true, doc_type: 'pdf' },
];

function makeDeferred() {
  let resolve, reject;
  let settled = false;
  const promise = new Promise((res, rej) => {
    resolve = (v) => { settled = true; res(v); };
    reject = (e) => { settled = true; rej(e); };
  });
  return { promise, resolve, reject, isSettled: () => settled };
}

// makeFakePdfJsDoc uses x=48..268, baseline y=160 in a 520x680 viewport.
// Keep these successful render targets on that line; unrelated regions must be rejected.
const evC2 = {
  event_id: 'ev_p1_c2',
  sequence: 1,
  role: 'retrieval',
  event_type: 'task_completed',
  status: 'completed',
  document_id: 'doc_c',
  accepted: true,
  evidence_refs: [{
    evidence_id: 'id_p1_c2',
    document_id: 'doc_c',
    doc_name: 'Paper C',
    page: 2,
    quote: 'Content of doc_c page 2',
    bbox: [0.08, 0.20, 0.54, 0.25],
  }],
};
const evA3 = {
  event_id: 'ev_p1_a3',
  sequence: 2,
  role: 'retrieval',
  event_type: 'task_completed',
  status: 'completed',
  document_id: 'doc_a',
  accepted: true,
  evidence_refs: [{
    evidence_id: 'id_p1_a3',
    document_id: 'doc_a',
    doc_name: 'Paper A',
    page: 3,
    quote: 'Content of doc_a page 3',
    bbox: [0.08, 0.20, 0.54, 0.25],
  }],
};
const evB5 = {
  event_id: 'ev_p1_b5',
  sequence: 3,
  role: 'reader',
  event_type: 'task_completed',
  status: 'completed',
  document_id: 'doc_b',
  accepted: true,
  evidence_refs: [{
    evidence_id: 'id_p1_b5',
    document_id: 'doc_b',
    doc_name: 'Paper B',
    page: 5,
    quote: 'Content of doc_b page 5',
    bbox: [0.08, 0.20, 0.54, 0.25],
  }],
};

async function runPreemptByB({ runId, pauseAt, mode }) {
  const gateA = makeDeferred();
  let pausedA = false;
  let sendEvB = false;

  const pdfDocA = makeFakePdfJsDoc('doc_a', 8, {
    onRender: ({ pageNo, markCanvas }) => {
      if (pauseAt === 'render' && pageNo === 3) {
        pausedA = true;
        return { promise: gateA.promise.then(() => markCanvas()), cancel: () => {} };
      }
      markCanvas();
      return { promise: Promise.resolve(), cancel: () => {} };
    },
  });
  const pdfDocB = makeFakePdfJsDoc('doc_b', 8);
  const pdfDocC = makeFakePdfJsDoc('doc_c', 8);

  const h = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes(`/api/runs/${runId}`)) {
        const evs = sendEvB ? [evA3, evB5] : [evA3];
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: runId,
            status: 'processing',
            document_ids: ['doc_a', 'doc_b', 'doc_c'],
            live_progress: { status: 'processing', is_finalized: false, documents: docs, motion_events: evs },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) return { promise: Promise.resolve(pdfDocA) };
      if (url.includes('/doc_b/')) return { promise: Promise.resolve(pdfDocB) };
      return { promise: Promise.resolve(pdfDocC) };
    },
    pdfRenderTextLayer: (params) => {
      const items = params?.textContentSource?.items || [];
      const firstText = String(items[0]?.str || '');
      const appendSpans = () => {
        if (params?.container && items.length > 0) {
          for (const it of items) {
            const span = h.winObj.document.createElement('span');
            span.textContent = String(it?.str || '');
            params.container.appendChild(span);
            if (Array.isArray(params.textDivs)) params.textDivs.push(span);
          }
        }
      };
      if (pauseAt === 'textLayer' && firstText.includes('doc_a page 3')) {
        pausedA = true;
        return { promise: gateA.promise.then(() => appendSpans()), cancel: () => {} };
      }
      appendSpans();
      return { promise: Promise.resolve(), cancel: () => {} };
    },
  });

  await h.hooks.viewDocumentInSidecar('doc_c', { pageNo: 2, isLiveSync: false });
  h.hooks.pollRunStatus(runId, h.makeNode('div'), `preempt ${mode} ${pauseAt}`, Date.now(), null);
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 10));
    if (pausedA) break;
  }
  const whileWaitingA = h.hooks.getViewerState();

  if (mode === 'evidence_b') {
    sendEvB = true;
    for (let i = 0; i < 80; i++) {
      await new Promise(r => setTimeout(r, 15));
      const st = h.hooks.getViewerState();
      if (st.currentPdfDocId === 'doc_b' && st.liveHighlightGroups.some(g => g.docId === 'doc_b' && g.page === 5)) {
        break;
      }
    }
    // Let B's smooth overlay scroll settle before snapshotting beforeLateA
    await new Promise(r => setTimeout(r, 60));
  } else {
    // User switches manually to doc_b page 5 with citation highlight
    await h.hooks.viewDocumentInSidecar('doc_b', { pageNo: 5, isLiveSync: false });
    await h.hooks.jumpToPdfPage(5, 'doc_b', 'Content of doc_b page 5', { exactDocument: true });
    await new Promise(r => setTimeout(r, 40));
  }
  // Freeze any scroll animation on B right before late A resolves by checking exact scrollTop preservation
  const settledScrollB = h.domById.pdfjsContainer.scrollTop;
  h.domById.pdfjsContainer.scrollTop = settledScrollB;
  const beforeLateA = h.hooks.getViewerState();
  h.hooks.clearActivePolling();

  // Resolve stale A late -> MUST NOT overwrite B!
  gateA.resolve();
  await new Promise(r => setTimeout(r, 50));
  const afterLateA = h.hooks.getViewerState();

  return { pausedA, whileWaitingA, beforeLateA, afterLateA };
}

async function runRenderErrorThenRetry({ runId, failAt }) {
  let failAttempts = 0;
  let phase = 'c2';
  let allowRetryPoll = false;
  let pollCount = 0;
  const failDoneGate = makeDeferred();

  const pdfDocA = makeFakePdfJsDoc('doc_a', 8, {
    onRender: ({ pageNo, markCanvas }) => {
      if (failAt === 'render' && pageNo === 3) {
        failAttempts += 1;
        if (failAttempts === 1) {
          return {
            promise: Promise.reject(new Error('simulated page.render failure')).finally(() => {
              setTimeout(() => failDoneGate.resolve(), 15);
            }),
            cancel: () => {},
          };
        }
      }
      markCanvas();
      return { promise: Promise.resolve(), cancel: () => {} };
    },
  });
  const pdfDocC = makeFakePdfJsDoc('doc_c', 8);

  const h = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes(`/api/runs/${runId}`)) {
        pollCount += 1;
        let evs = [evC2];
        if (phase === 'a3_fail_once') {
          evs = [evC2, evA3];
          // Hold further retries until we snapshot state right after attempt 1 fails
          if (!allowRetryPoll && failAttempts >= 1) {
            // Return same snapshot only after allowRetryPoll flips; meanwhile keep returning [evC2] so attempt 1 failure stays observable
            evs = [evC2];
          }
        } else if (phase === 'a3_retry') {
          evs = [evC2, evA3];
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: runId,
            status: 'processing',
            document_ids: ['doc_a', 'doc_b', 'doc_c'],
            live_progress: { status: 'processing', is_finalized: false, documents: docs, motion_events: evs },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) return { promise: Promise.resolve(pdfDocA) };
      return { promise: Promise.resolve(pdfDocC) };
    },
    pdfRenderTextLayer: (params) => {
      const items = params?.textContentSource?.items || [];
      const firstText = String(items[0]?.str || '');
      if (failAt === 'textLayer' && firstText.includes('doc_a page 3')) {
        failAttempts += 1;
        if (failAttempts === 1) {
          return {
            promise: Promise.reject(new Error('simulated renderTextLayer failure')).finally(() => {
              setTimeout(() => failDoneGate.resolve(), 15);
            }),
            cancel: () => {},
          };
        }
      }
      if (params?.container && items.length > 0) {
        for (const it of items) {
          const span = h.winObj.document.createElement('span');
          span.textContent = String(it?.str || '');
          params.container.appendChild(span);
          if (Array.isArray(params.textDivs)) params.textDivs.push(span);
        }
      }
      return { promise: Promise.resolve(), cancel: () => {} };
    },
  });

  // Step 1: Establish doc_c page 2 via live sync (so cursor = ev_p1_c2 AND live highlight on C p.2!)
  h.hooks.pollRunStatus(runId, h.makeNode('div'), `retry ${failAt}`, Date.now(), null);
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 15));
    const st = h.hooks.getViewerState();
    if (st.currentPdfDocId === 'doc_c' && st.sidecarSyncDebug?.committedCursor?.eventId === 'ev_p1_c2' && st.liveHighlightGroups.length > 0) {
      break;
    }
  }
  const baselineC2 = h.hooks.getViewerState();

  // Step 2: Send evA3 which fails once at page.render() or renderTextLayer()
  phase = 'a3_fail_once';
  await failDoneGate.promise;
  await new Promise(r => setTimeout(r, 30));
  const afterFailure = h.hooks.getViewerState();

  // Step 3: Resend the same snapshot -> attempt 2 succeeds -> switches atomically to doc_a page 3 with highlight!
  let atomicSnapshotAtTitleUpdate = null;
  const titleEl = h.domById.sidecarDocTitle;
  const origDesc = Object.getOwnPropertyDescriptor(titleEl, 'textContent');
  Object.defineProperty(titleEl, 'textContent', {
    configurable: true,
    get() { return origDesc.get.call(this); },
    set(v) {
      origDesc.set.call(this, v);
      if (String(v || '').includes('Paper A') && !atomicSnapshotAtTitleUpdate) {
        const st = h.hooks.getViewerState();
        atomicSnapshotAtTitleUpdate = {
          currentPdfDocId: st.currentPdfDocId,
          stackDocId: st.stackDocId,
          currentPdfPage: st.currentPdfPage,
          pageIndicator: st.pageIndicator,
          activeSlotRendered: st.activeSlotRendered,
          activeSlotCanvasTag: st.activeSlotCanvasTag,
          activeSlotText: st.activeSlotText,
          committedCursorBeforeReturn: st.sidecarSyncDebug?.committedCursor?.eventId || null,
        };
      }
    },
  });
  allowRetryPoll = true;
  phase = 'a3_retry';
  for (let i = 0; i < 80; i++) {
    await new Promise(r => setTimeout(r, 15));
    const st = h.hooks.getViewerState();
    if (st.currentPdfDocId === 'doc_a' && st.sidecarSyncDebug?.committedCursor?.eventId === 'ev_p1_a3' && st.liveHighlightGroups.some(g => g.docId === 'doc_a' && g.page === 3)) {
      break;
    }
  }
  const afterRetrySuccess = h.hooks.getViewerState();
  h.hooks.clearActivePolling();

  return { failAttempts, baselineC2, afterFailure, atomicSnapshotAtTitleUpdate, afterRetrySuccess };
}

(async () => {
  const evBOnRender = await runPreemptByB({ runId: 'run_p1_evb_render', pauseAt: 'render', mode: 'evidence_b' });
  const evBOnTextLayer = await runPreemptByB({ runId: 'run_p1_evb_text', pauseAt: 'textLayer', mode: 'evidence_b' });
  const userBOnRender = await runPreemptByB({ runId: 'run_p1_userb_render', pauseAt: 'render', mode: 'user_b' });
  const userBOnTextLayer = await runPreemptByB({ runId: 'run_p1_userb_text', pauseAt: 'textLayer', mode: 'user_b' });
  const retryRender = await runRenderErrorThenRetry({ runId: 'run_p1_retry_render', failAt: 'render' });
  const retryTextLayer = await runRenderErrorThenRetry({ runId: 'run_p1_retry_text', failAt: 'textLayer' });

  console.log(JSON.stringify({
    evBOnRender,
    evBOnTextLayer,
    userBOnRender,
    userBOnTextLayer,
    retryRender,
    retryTextLayer,
  }));
  process.exit(0);
})();
"""
    )

    for label in ("evBOnRender", "evBOnTextLayer"):
        sc = data[label]
        assert sc["pausedA"] is True
        assert sc["whileWaitingA"]["currentPdfDocId"] == "doc_c"
        assert sc["whileWaitingA"]["currentPdfPage"] == 2
        for phase in ("beforeLateA", "afterLateA"):
            st = sc[phase]
            assert st["currentPdfDocId"] == "doc_b", f"{label}.{phase}: expected doc_b: {st}"
            assert st["stackDocId"] == "doc_b"
            assert st["currentPdfPage"] == 5
            assert st["pageIndicator"] == "Trang 5 / 8"
            assert "Paper B" in st["sidecarTitle"]
            assert "/doc_b/file" in st["downloadHref"]
            assert st["pdfRenderJobCounter"] == sc["beforeLateA"]["pdfRenderJobCounter"]
            assert st["scrollTop"] >= 2300, f"{label}.{phase}: scrollTop jumped away from page 5: {st}"
            assert st["activeSlotCanvasTag"] == "doc_b:p5"
            assert "Content of doc_b page 5" in st["activeSlotText"]
            assert any(g["docId"] == "doc_b" and g["page"] == 5 for g in st["liveHighlightGroups"]), (
                f"{label}.{phase}: missing doc_b p.5 live highlight: {st}"
            )
            assert all(g["docId"] != "doc_a" for g in st["liveHighlightGroups"])
            if st["sidecarSyncDebug"]:
                assert st["sidecarSyncDebug"]["committedCursor"]["eventId"] == "ev_p1_b5"

    for label in ("userBOnRender", "userBOnTextLayer"):
        sc = data[label]
        assert sc["pausedA"] is True
        assert sc["whileWaitingA"]["currentPdfDocId"] == "doc_c"
        for phase in ("beforeLateA", "afterLateA"):
            st = sc[phase]
            assert st["currentPdfDocId"] == "doc_b", f"{label}.{phase}: user doc_b overwritten: {st}"
            assert st["stackDocId"] == "doc_b"
            assert st["currentPdfPage"] == 5
            assert st["pageIndicator"] == "Trang 5 / 8"
            assert "Paper B" in st["sidecarTitle"]
            assert "/doc_b/file" in st["downloadHref"]
            assert st["pdfRenderJobCounter"] == sc["beforeLateA"]["pdfRenderJobCounter"]
            assert st["scrollTop"] >= 2300, f"{label}.{phase}: scrollTop jumped away from page 5: {st}"
            assert st["activeSlotCanvasTag"] == "doc_b:p5"
            assert "Content of doc_b page 5" in st["activeSlotText"]
            assert st["citationHighlightCount"] >= 1
            assert all(g["docId"] != "doc_a" for g in st["liveHighlightGroups"])

    for label in ("retryRender", "retryTextLayer"):
        sc = data[label]
        assert sc["failAttempts"] >= 2, f"{label}: expected retry after 1st failure: {sc}"
        base = sc["baselineC2"]
        assert base["currentPdfDocId"] == "doc_c"
        assert base["currentPdfPage"] == 2
        assert base["sidecarSyncDebug"]["committedCursor"]["eventId"] == "ev_p1_c2"

        fail_st = sc["afterFailure"]
        assert fail_st["currentPdfDocId"] == "doc_c", f"{label}: failure must keep doc_c: {fail_st}"
        assert fail_st["stackDocId"] == "doc_c"
        assert fail_st["currentPdfPage"] == 2
        assert fail_st["pageIndicator"] == "Trang 2 / 8"
        assert "Paper C" in fail_st["sidecarTitle"]
        assert "/doc_c/file" in fail_st["downloadHref"]
        assert fail_st["pdfRenderJobCounter"] == base["pdfRenderJobCounter"]
        assert 500 <= fail_st["scrollTop"] <= 800, f"{label}: failure shifted scrollTop away from C p.2: {fail_st}"
        assert fail_st["activeSlotCanvasTag"] == "doc_c:p2"
        assert "Content of doc_c page 2" in fail_st["activeSlotText"]
        assert any(g["docId"] == "doc_c" and g["page"] == 2 for g in fail_st["liveHighlightGroups"])
        assert fail_st["sidecarSyncDebug"]["committedCursor"]["eventId"] == "ev_p1_c2"
        assert fail_st["sidecarSyncDebug"]["hasInFlight"] is False

        atom = sc["atomicSnapshotAtTitleUpdate"]
        assert atom is not None, f"{label}: expected synchronous swap callback when switching to Paper A"
        assert atom["currentPdfDocId"] == "doc_a"
        assert atom["stackDocId"] == "doc_a"
        assert atom["currentPdfPage"] == 3
        assert atom["pageIndicator"] == "Trang 3 / 8"
        assert atom["activeSlotRendered"] is True
        assert atom["activeSlotCanvasTag"] == "doc_a:p3"
        assert "Content of doc_a page 3" in atom["activeSlotText"]
        assert atom["committedCursorBeforeReturn"] == "ev_p1_c2", (
            f"{label}: cursor must only advance AFTER viewDocumentInSidecar returns ok:true: {atom}"
        )

        ok_st = sc["afterRetrySuccess"]
        assert ok_st["currentPdfDocId"] == "doc_a", f"{label}: retry success must switch to doc_a: {ok_st}"
        assert ok_st["stackDocId"] == "doc_a"
        assert ok_st["currentPdfPage"] == 3
        assert ok_st["pageIndicator"] == "Trang 3 / 8"
        assert "Paper A" in ok_st["sidecarTitle"]
        assert "/doc_a/file" in ok_st["downloadHref"]
        assert ok_st["scrollTop"] >= 1100, f"{label}: retry success did not scroll to A p.3: {ok_st}"
        assert ok_st["activeSlotCanvasTag"] == "doc_a:p3"
        assert "Content of doc_a page 3" in ok_st["activeSlotText"]
        assert ok_st["sidecarSyncDebug"]["committedCursor"]["eventId"] == "ev_p1_a3"
        assert any(g["docId"] == "doc_a" and g["page"] == 3 for g in ok_st["liveHighlightGroups"]), (
            f"{label}: missing doc_a p.3 evidence highlight after retry: {ok_st}"
        )


# ---------------------------------------------------------------------------
# Repro P2 & Rows 4 & 5 (must FAIL on 87e8c11, PASS after P2 fix):
#   (4a) Repeated snapshot with location seq s=5 in motion_events across 5 polls
#        (plus lower seq <= 5) -> getDocument() called ONCE, opens page 1 cleanly.
#   (4b) Repeated snapshot where location seq s=9 exists ONLY in backend snapshot
#        `latest_accepted_location_sequence` (evicted from motion_events) across
#        5 polls -> getDocument() called ONCE, opens page 1 cleanly.
#   (5a) Truly newer location s+1 (in buffer): cancels old default flight ONCE,
#        replacement default load with baseline s+1 is shared across subsequent polls.
#   (5b) Truly newer location s+1 (ONLY in backend snapshot): same guarantee.
#   (5c) Cancellation paths preserved during default load: qualifying evidence B p.5,
#        manual user switch, terminal run cancel, and error -> retry release.
# ---------------------------------------------------------------------------
def test_42_p2_repro_repeated_location_snapshot_reuses_default_load():
    data = _run_node(
        _REAL_APP_JS_HARNESS
        + f"\nconst MOTION_PATH = {json.dumps(MOTION_JS)};\n"
        + f"const APP_PATH = {json.dumps(str(APP_JS))};\n"
        + r"""
const docs = [
  { id: 'doc_a', name: 'Paper A.pdf', title: 'Paper A', has_pdf: true, doc_type: 'pdf' },
  { id: 'doc_b', name: 'Paper B.pdf', title: 'Paper B', has_pdf: true, doc_type: 'pdf' },
];

function makeDeferred() {
  let resolve, reject;
  let settled = false;
  const promise = new Promise((res, rej) => {
    resolve = (v) => { settled = true; res(v); };
    reject = (e) => { settled = true; rej(e); };
  });
  return { promise, resolve, reject, isSettled: () => settled };
}

async function runRepeatedLocScenario({ runId, snapshotOnly }) {
  const initGate = makeDeferred();
  let getDocCalls = 0;
  let pollCount = 0;

  const h = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes(`/api/runs/${runId}`)) {
        pollCount += 1;
        const lp = snapshotOnly
          ? {
              status: 'processing',
              is_finalized: false,
              documents: docs,
              latest_accepted_location_sequence: pollCount === 4 ? 7 : 9,
              motion_events: [
                { event_id: `${runId}_f1`, sequence: 10, role: 'summarizer', event_type: 'task_started', status: 'running', accepted: true },
              ],
            }
          : {
              status: 'processing',
              is_finalized: false,
              documents: docs,
              latest_accepted_location_sequence: 5,
              motion_events: [
                { event_id: `${runId}_start`, sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', accepted: true },
                { event_id: `${runId}_loc5`, sequence: 5, role: 'reader', event_type: 'node_completed', status: 'completed', document_id: 'doc_b', accepted: true, location_ref: { document_id: 'doc_b', doc_name: 'Paper B', page: 4 } },
              ],
            };
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: runId,
            status: 'processing',
            document_ids: ['doc_a', 'doc_b'],
            live_progress: lp,
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) {
        getDocCalls += 1;
        return { promise: initGate.promise };
      }
      return { promise: Promise.resolve(makeFakePdfJsDoc('doc_b', 8)) };
    },
  });

  h.hooks.pollRunStatus(runId, h.makeNode('div'), `p2 repeat ${snapshotOnly}`, Date.now(), null);
  for (let i = 0; i < 80; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (pollCount >= 5) break;
  }
  const during5Polls = {
    pollCount,
    getDocCalls,
    viewer: h.hooks.getViewerState(),
  };

  initGate.resolve(makeFakePdfJsDoc('doc_a', 8));
  for (let i = 0; i < 50; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (h.hooks.getViewerState().currentPdfDocId === 'doc_a') break;
  }
  const afterResolve = {
    getDocCalls,
    viewer: h.hooks.getViewerState(),
  };
  h.hooks.clearActivePolling();

  return { during5Polls, afterResolve };
}

async function runNewerLocScenario({ runId, snapshotOnly, baseSeq }) {
  const gateFlight1 = makeDeferred();
  const gateFlight2 = makeDeferred();
  let getDocCalls = 0;
  let pollCount = 0;
  let currentSeq = baseSeq;

  const h = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes(`/api/runs/${runId}`)) {
        pollCount += 1;
        // Poll 1..2: baseline seq s; Poll 3..6: truly newer seq s + 1 repeated
        if (pollCount >= 3) currentSeq = baseSeq + 1;
        const lp = snapshotOnly
          ? {
              status: 'processing',
              is_finalized: false,
              documents: docs,
              latest_accepted_location_sequence: currentSeq,
              motion_events: [
                { event_id: `${runId}_fill`, sequence: currentSeq + 5, role: 'summarizer', event_type: 'task_started', status: 'running', accepted: true },
              ],
            }
          : {
              status: 'processing',
              is_finalized: false,
              documents: docs,
              latest_accepted_location_sequence: currentSeq,
              motion_events: [
                { event_id: `${runId}_start`, sequence: 1, role: 'supervisor', event_type: 'run_started', status: 'running', accepted: true },
                { event_id: `${runId}_loc_${currentSeq}`, sequence: currentSeq, role: 'reader', event_type: 'node_completed', status: 'completed', document_id: 'doc_b', accepted: true, location_ref: { document_id: 'doc_b', doc_name: 'Paper B', page: 4 } },
              ],
            };
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: runId,
            status: 'processing',
            document_ids: ['doc_a', 'doc_b'],
            live_progress: lp,
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => {
      if (url.includes('/doc_a/')) {
        getDocCalls += 1;
        if (getDocCalls === 1) return { promise: gateFlight1.promise };
        return { promise: gateFlight2.promise };
      }
      return { promise: Promise.resolve(makeFakePdfJsDoc('doc_b', 8)) };
    },
  });

  h.hooks.pollRunStatus(runId, h.makeNode('div'), `p2 newer loc ${snapshotOnly}`, Date.now(), null);
  for (let i = 0; i < 100; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (pollCount >= 6) break;
  }
  const afterRepeatedNewerLoc = {
    pollCount,
    getDocCalls,
    viewer: h.hooks.getViewerState(),
  };

  // Resolve cancelled flight 1 late -> MUST NOT mount doc_a (still waiting on flight 2!)
  gateFlight1.resolve(makeFakePdfJsDoc('doc_a', 8));
  await new Promise(r => setTimeout(r, 35));
  const afterLateFlight1 = {
    getDocCalls,
    viewer: h.hooks.getViewerState(),
  };

  // Resolve replacement flight 2 -> MUST mount doc_a page 1 cleanly!
  gateFlight2.resolve(makeFakePdfJsDoc('doc_a', 8));
  for (let i = 0; i < 50; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (h.hooks.getViewerState().currentPdfDocId === 'doc_a') break;
  }
  const afterFlight2Resolve = {
    getDocCalls,
    viewer: h.hooks.getViewerState(),
  };
  h.hooks.clearActivePolling();

  return { afterRepeatedNewerLoc, afterLateFlight1, afterFlight2Resolve };
}

async function runDefaultCancelPaths() {
  const evB5 = {
    event_id: 'ev_p2_b5',
    sequence: 6,
    role: 'reader',
    event_type: 'task_completed',
    status: 'completed',
    document_id: 'doc_b',
    accepted: true,
    evidence_refs: [{
      evidence_id: 'id_p2_b5',
      document_id: 'doc_b',
      doc_name: 'Paper B',
      page: 5,
      quote: 'Content of doc_b page 5',
      bbox: [0.12, 0.40, 0.84, 0.50],
    }],
  };

  // (a) Qualifying new evidence preempts default load
  const gateInitEv = makeDeferred();
  let sendEv = false;
  const hEv = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_p2_ev')) {
        const evs = sendEv
          ? [{ event_id: 'l5', sequence: 5, role: 'reader', event_type: 'node_completed', status: 'completed', document_id: 'doc_a', accepted: true, location_ref: { document_id: 'doc_a', page: 2 } }, evB5]
          : [{ event_id: 'l5', sequence: 5, role: 'reader', event_type: 'node_completed', status: 'completed', document_id: 'doc_a', accepted: true, location_ref: { document_id: 'doc_a', page: 2 } }];
        return { ok: true, status: 200, json: async () => ({ id: 'run_p2_ev', status: 'processing', document_ids: ['doc_a', 'doc_b'], live_progress: { status: 'processing', is_finalized: false, documents: docs, latest_accepted_location_sequence: 5, motion_events: evs } }) };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => url.includes('/doc_a/') ? { promise: gateInitEv.promise } : { promise: Promise.resolve(makeFakePdfJsDoc('doc_b', 8)) },
  });
  hEv.hooks.pollRunStatus('run_p2_ev', hEv.makeNode('div'), 'p2 ev cancel', Date.now(), null);
  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 10));
    if (hEv.hooks.getViewerState().sidecarSyncDebug?.inFlightKind === 'initial') break;
  }
  sendEv = true;
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (hEv.hooks.getViewerState().currentPdfDocId === 'doc_b') break;
  }
  hEv.hooks.clearActivePolling();
  gateInitEv.resolve(makeFakePdfJsDoc('doc_a', 8));
  await new Promise(r => setTimeout(r, 40));
  const byEvidence = hEv.hooks.getViewerState();

  // (b) User switch cancels default load
  const gateInitUser = makeDeferred();
  const hUser = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_p2_user')) {
        return { ok: true, status: 200, json: async () => ({ id: 'run_p2_user', status: 'processing', document_ids: ['doc_a', 'doc_b'], live_progress: { status: 'processing', is_finalized: false, documents: docs, latest_accepted_location_sequence: 5, motion_events: [] } }) };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: (url) => url.includes('/doc_a/') ? { promise: gateInitUser.promise } : { promise: Promise.resolve(makeFakePdfJsDoc('doc_b', 8)) },
  });
  hUser.hooks.pollRunStatus('run_p2_user', hUser.makeNode('div'), 'p2 user cancel', Date.now(), null);
  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 10));
    if (hUser.hooks.getViewerState().sidecarSyncDebug?.inFlightKind === 'initial') break;
  }
  await hUser.hooks.viewDocumentInSidecar('doc_b', { pageNo: 3, isLiveSync: false });
  hUser.hooks.clearActivePolling();
  gateInitUser.resolve(makeFakePdfJsDoc('doc_a', 8));
  await new Promise(r => setTimeout(r, 40));
  const byUserSwitch = hUser.hooks.getViewerState();

  // (c) Run end cancels default load
  const gateInitEnd = makeDeferred();
  let endRun = false;
  const hEnd = bootRealAppHarness({
    motionPath: MOTION_PATH,
    appPath: APP_PATH,
    documents: docs,
    fetchHandler: async (url) => {
      if (url.includes('/api/runs/run_p2_end')) {
        if (!endRun) {
          return { ok: true, status: 200, json: async () => ({ id: 'run_p2_end', status: 'processing', document_ids: ['doc_a', 'doc_b'], live_progress: { status: 'processing', is_finalized: false, documents: docs, latest_accepted_location_sequence: 5, motion_events: [] } }) };
        }
        return { ok: true, status: 200, json: async () => ({ id: 'run_p2_end', status: 'cancelled', document_ids: ['doc_a', 'doc_b'], live_progress: { status: 'cancelled', is_finalized: true, terminal_event_id: 't_end', documents: docs, motion_events: [{ event_id: 't_end', sequence: 6, role: 'supervisor', event_type: 'run_cancelled', status: 'cancelled', accepted: true }] } }) };
      }
      return { ok: true, status: 200, json: async () => ({ sessions: [], documents: docs }) };
    },
    pdfGetDocument: () => ({ promise: gateInitEnd.promise }),
  });
  hEnd.hooks.pollRunStatus('run_p2_end', hEnd.makeNode('div'), 'p2 run end', Date.now(), null);
  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 10));
    if (hEnd.hooks.getViewerState().sidecarSyncDebug?.inFlightKind === 'initial') break;
  }
  endRun = true;
  for (let i = 0; i < 50; i++) {
    await new Promise(r => setTimeout(r, 15));
    if (!hEnd.hooks.getViewerState().hasActiveSidecarSync) break;
  }
  gateInitEnd.resolve(makeFakePdfJsDoc('doc_a', 8));
  await new Promise(r => setTimeout(r, 40));
  const byRunEnd = hEnd.hooks.getViewerState();

  return { byEvidence, byUserSwitch, byRunEnd };
}

(async () => {
  const repBuffer = await runRepeatedLocScenario({ runId: 'run_repro_p2_buf', snapshotOnly: false });
  const repSnapshotOnly = await runRepeatedLocScenario({ runId: 'run_repro_p2_snap', snapshotOnly: true });
  const newerBuffer = await runNewerLocScenario({ runId: 'run_p2_newer_buf', snapshotOnly: false, baseSeq: 5 });
  const newerSnapshotOnly = await runNewerLocScenario({ runId: 'run_p2_newer_snap', snapshotOnly: true, baseSeq: 12 });
  const cancelPaths = await runDefaultCancelPaths();

  console.log(JSON.stringify({
    repBuffer,
    repSnapshotOnly,
    newerBuffer,
    newerSnapshotOnly,
    cancelPaths,
  }));
  process.exit(0);
})();
"""
    )

    for label, expected_baseline in (("repBuffer", 5), ("repSnapshotOnly", 9)):
        sc = data[label]
        d = sc["during5Polls"]
        assert d["pollCount"] >= 5
        assert d["getDocCalls"] == 1, f"{label}: 5 polls with same location seq must call getDocument once, got {d['getDocCalls']}: {d}"
        assert d["viewer"]["sidecarSyncDebug"]["hasInFlight"] is True
        assert d["viewer"]["sidecarSyncDebug"]["inFlightKind"] == "initial"
        assert d["viewer"]["sidecarSyncDebug"]["inFlightDocId"] == "doc_a"
        assert d["viewer"]["sidecarSyncDebug"]["inFlightLocationBaselineSeq"] == expected_baseline

        a = sc["afterResolve"]
        assert a["getDocCalls"] == 1
        assert a["viewer"]["currentPdfDocId"] == "doc_a"
        assert a["viewer"]["currentPdfPage"] == 1
        assert a["viewer"]["stackDocId"] == "doc_a"
        assert a["viewer"]["pageIndicator"] == "Trang 1 / 8"
        assert a["viewer"]["activeSlotCanvasTag"] == "doc_a:p1"
        assert "Content of doc_a page 1" in a["viewer"]["activeSlotText"]

    for label, next_seq in (("newerBuffer", 6), ("newerSnapshotOnly", 13)):
        sc = data[label]
        mid = sc["afterRepeatedNewerLoc"]
        assert mid["pollCount"] >= 6
        assert mid["getDocCalls"] == 2, (
            f"{label}: expected 1 initial load + 1 shared replacement after s+1, got {mid['getDocCalls']}: {mid}"
        )
        assert mid["viewer"]["sidecarSyncDebug"]["hasInFlight"] is True
        assert mid["viewer"]["sidecarSyncDebug"]["inFlightKind"] == "initial"
        assert mid["viewer"]["sidecarSyncDebug"]["inFlightLocationBaselineSeq"] == next_seq

        late1 = sc["afterLateFlight1"]
        assert late1["viewer"]["currentPdfDocId"] is None, f"{label}: cancelled flight 1 must NOT mount: {late1}"

        done2 = sc["afterFlight2Resolve"]
        assert done2["getDocCalls"] == 2
        assert done2["viewer"]["currentPdfDocId"] == "doc_a"
        assert done2["viewer"]["currentPdfPage"] == 1
        assert done2["viewer"]["activeSlotCanvasTag"] == "doc_a:p1"

    cp = data["cancelPaths"]
    assert cp["byEvidence"]["currentPdfDocId"] == "doc_b"
    assert cp["byEvidence"]["currentPdfPage"] == 5
    assert cp["byUserSwitch"]["currentPdfDocId"] == "doc_b"
    assert cp["byUserSwitch"]["currentPdfPage"] == 3
    assert cp["byRunEnd"]["currentPdfDocId"] is None










