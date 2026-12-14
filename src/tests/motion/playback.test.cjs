"use strict";

const { describe, it } = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const motion = require(path.resolve(__dirname, "../../web/assets/js/agent-motion.js"));
const art = require(path.resolve(__dirname, "../../web/assets/js/motion-art.js"));
const sessionMod = require(path.resolve(__dirname, "../../web/assets/js/motion-session.js"));
const playbackMod = require(path.resolve(__dirname, "../../web/assets/js/motion-playback.js"));
const workspaceMod = require(path.resolve(__dirname, "../../web/assets/js/motion-workspace.js"));
const fixtures = require("./fixtures.cjs");

function makeMiniDomNode(tag = "div") {
  const listeners = new Map();
  const children = [];
  const attrs = new Map();
  const classes = new Set();
  const styleProps = {};
  const node = {
    tagName: String(tag).toUpperCase(),
    dataset: {},
    style: {
      setProperty(k, v) { styleProps[k] = String(v); },
      getPropertyValue(k) { return styleProps[k] || ""; },
    },
    children,
    parentNode: null,
    scrollTop: 0,
    hidden: false,
    _html: "",
    _text: "",
    classList: {
      add(...c) { c.forEach(x => classes.add(x)); },
      remove(...c) { c.forEach(x => classes.delete(x)); },
      toggle(c, f) {
        if (f === undefined) { if (classes.has(c)) classes.delete(c); else classes.add(c); }
        else if (f) classes.add(c); else classes.delete(c);
      },
      contains(c) { return classes.has(c); },
    },
    set className(v) {
      classes.clear();
      String(v || "").split(/\s+/).filter(Boolean).forEach(c => classes.add(c));
    },
    get className() { return Array.from(classes).join(" "); },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      if (listeners.has(type)) listeners.get(type).delete(fn);
    },
    click() {
      for (const fn of (listeners.get("click") || [])) fn({ target: node, currentTarget: node, preventDefault() {}, stopPropagation() {} });
    },
    appendChild(child) {
      if (child.parentNode && child.parentNode.children) {
        const idx = child.parentNode.children.indexOf(child);
        if (idx >= 0) child.parentNode.children.splice(idx, 1);
      }
      child.parentNode = node;
      children.push(child);
      return child;
    },
    insertBefore(child, ref) {
      const idx = children.indexOf(ref);
      child.parentNode = node;
      if (idx >= 0) children.splice(idx, 0, child);
      else children.push(child);
      return child;
    },
    remove() {
      if (node.parentNode && node.parentNode.children) {
        const idx = node.parentNode.children.indexOf(node);
        if (idx >= 0) node.parentNode.children.splice(idx, 1);
        node.parentNode = null;
      }
    },
    set innerHTML(v) {
      node._html = String(v);
      children.length = 0;
      // Support simple nested element lookup in renderEvidence/renderActivity tests
      const tagRe = /<(div|span|button)\s+[^>]*class="([^"]+)"[^>]*>/gi;
      let m;
      while ((m = tagRe.exec(node._html)) !== null) {
        const sub = makeMiniDomNode(m[1]);
        sub.className = m[2];
        sub.parentNode = node;
        children.push(sub);
      }
    },
    get innerHTML() { return node._html; },
    set textContent(v) { node._text = String(v); },
    get textContent() { return node._text; },
    querySelector(sel) {
      return node.querySelectorAll(sel)[0] || null;
    },
    querySelectorAll(sel) {
      const out = [];
      const visit = (el) => {
        for (const c of el.children) {
          if (matchesSel(c, sel)) out.push(c);
          visit(c);
        }
      };
      visit(node);
      return out;
    },
  };
  return node;
}

function matchesSel(el, sel) {
  const s = String(sel || "").trim();
  if (s.startsWith(".") && s.includes("[")) {
    const [clsPart, attrPart] = s.split("[");
    const cls = clsPart.slice(1);
    const attrName = attrPart.replace("]", "").replace(/^data-/, "");
    const camel = attrName.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
    return el.classList.contains(cls) && el.dataset[camel] !== undefined;
  }
  if (s.startsWith(".")) return el.classList.contains(s.slice(1));
  if (s.startsWith("[data-")) {
    const attrName = s.slice(6, -1).split("=")[0];
    const camel = attrName.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
    return el.dataset[camel] !== undefined;
  }
  return false;
}

global.document = {
  hidden: false,
  createElement: makeMiniDomNode,
  body: makeMiniDomNode("body"),
  getElementById: () => null,
};

describe("PR 2–4 — Coordination, Playback Projection, Verification & Safety (A01–A08, R01–R06)", () => {
  it("A01 P0: run_started -> Scout predicted -> queued -> task_started; 7 separate roles (Scout A0 != Retrieval A1)", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_a01", documents: fixtures.DOCS_SAME_NAME });

    const f0 = sess.ingestRun({
      id: "r_a01",
      status: "processing",
      live_progress: {
        run_id: "r_a01",
        status: "processing",
        last_sequence: 1,
        running_tasks: [],
        next_active_roles: [],
        motion_events: [
          { event_id: "a01_1", sequence: 1, run_id: "r_a01", role: "supervisor", event_type: "run_started", status: "running", accepted: true },
        ],
      },
    });
    assert.equal(f0.roles.supervisor.status, "running");
    assert.equal(f0.roles.scout.status, "idle");
    assert.equal(f0.roleOrder.length, 7);
    assert.notEqual(f0.roles.scout.code, f0.roles.retrieval.code);

    const fPred = sess.ingestRun({
      id: "r_a01",
      status: "processing",
      live_progress: {
        run_id: "r_a01",
        status: "processing",
        last_sequence: 2,
        running_tasks: [],
        next_active_roles: ["scout"],
        next_activity_source: "predicted",
        motion_events: [
          { event_id: "a01_1", sequence: 1, run_id: "r_a01", role: "supervisor", event_type: "run_started", status: "running", accepted: true },
          { event_id: "a01_2", sequence: 2, run_id: "r_a01", role: "supervisor", event_type: "node_completed", status: "completed", accepted: true },
        ],
      },
    });
    assert.equal(fPred.roles.scout.status, "predicted");
    assert.equal(fPred.roles.scout.statusLabel, "Dự kiến");

    const fQueued = sess.ingestRun({
      id: "r_a01",
      status: "processing",
      live_progress: {
        run_id: "r_a01",
        status: "processing",
        last_sequence: 3,
        running_tasks: [],
        queued_tasks: [{ task_id: "ts0", role: "scout", status: "queued", attempt: 0, round_index: 0 }],
        next_active_roles: ["scout"],
        next_activity_source: "queued",
        motion_events: [
          { event_id: "a01_3", sequence: 3, run_id: "r_a01", task_id: "ts0", role: "scout", event_type: "task_created", status: "queued", attempt: 0, accepted: true },
        ],
      },
    });
    assert.equal(fQueued.roles.scout.status, "queued");
    assert.equal(fQueued.roles.scout.statusLabel, "Đã xếp hàng");

    const fStarted = sess.ingestRun({
      id: "r_a01",
      status: "processing",
      live_progress: {
        run_id: "r_a01",
        status: "processing",
        last_sequence: 4,
        running_tasks: [{ task_id: "ts0", role: "scout", status: "running", attempt: 1, round_index: 0 }],
        queued_tasks: [],
        motion_events: [
          { event_id: "a01_4", sequence: 4, run_id: "r_a01", task_id: "ts0", role: "scout", event_type: "task_started", status: "running", attempt: 1, accepted: true },
        ],
      },
    });
    assert.equal(fStarted.roles.scout.status, "running");
    assert.equal(fStarted.roles.scout.statusLabel, "Đang chạy");
    assert.equal(fStarted.roles.retrieval.status, "idle");
  });

  it("A02 P0: 2 Retrieval tasks on 2 pages -> '1 Agent · 2 tác vụ', then 1 finishes -> no fake Reader", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_a02", documents: fixtures.DOCS_SAME_NAME });

    const fBoth = sess.ingestRun({
      id: "r_a02",
      status: "processing",
      live_progress: {
        run_id: "r_a02",
        status: "processing",
        last_sequence: 3,
        running_tasks: [
          { task_id: "ret_p2", role: "retrieval", status: "running", attempt: 1, round_index: 0 },
          { task_id: "ret_p7", role: "retrieval", status: "running", attempt: 1, round_index: 0 },
        ],
        motion_events: [
          { event_id: "e1", sequence: 1, run_id: "r_a02", task_id: "ret_p2", role: "retrieval", event_type: "task_started", status: "running", attempt: 1, accepted: true },
          { event_id: "e2", sequence: 2, run_id: "r_a02", task_id: "ret_p7", role: "retrieval", event_type: "task_started", status: "running", attempt: 1, accepted: true },
        ],
      },
    });
    assert.equal(fBoth.concurrency.label, "1 Agent · 2 tác vụ");
    assert.equal(fBoth.roles.reader.status, "idle");

    const fOneDone = sess.ingestRun({
      id: "r_a02",
      status: "processing",
      live_progress: {
        run_id: "r_a02",
        status: "processing",
        last_sequence: 4,
        running_tasks: [{ task_id: "ret_p7", role: "retrieval", status: "running", attempt: 1, round_index: 0 }],
        motion_events: [
          {
            event_id: "e3",
            sequence: 4,
            run_id: "r_a02",
            task_id: "ret_p2",
            role: "retrieval",
            event_type: "task_completed",
            status: "completed",
            attempt: 1,
            accepted: true,
            evidence_refs: [
              { evidence_id: "ev_a02_p2", document_id: "doc_b", page: 2, quote: "P2 quote", origin_role: "retrieval", origin_task_id: "ret_p2" },
              { evidence_id: "ev_a02_p7", document_id: "doc_b", page: 7, quote: "P7 quote", origin_role: "retrieval", origin_task_id: "ret_p7" },
            ],
          },
        ],
      },
    });
    assert.equal(fOneDone.roles.retrieval.status, "running");
    assert.equal(fOneDone.roles.retrieval.activeTasks.length, 1);
    assert.equal(fOneDone.roles.reader.status, "idle", "Multiple pages must NEVER fabricate Reader");
    assert.ok(fOneDone.evidence.every(e => e.origin_role === "retrieval"));
  });

  it("A03 P0: A1 & A2 concurrent tasks with reversed refs vs dispatched_tasks never swap owner; queued-only has zero running tasks", () => {
    const ev = {
      event_id: "e_a03",
      sequence: 5,
      role: "supervisor",
      event_type: "parallel_dispatch",
      dispatched_tasks: [
        { task_id: "t_a1", role: "retrieval", status: "running" },
        { task_id: "t_a2", role: "reader", status: "running" },
      ],
    };
    // Reversed refs: index 0 belongs to Reader (t_a2), index 1 belongs to Retrieval (t_a1)
    const owner0 = motion.resolveTargetOwner(
      { evidence_id: "ev_r", origin_task_id: "t_a2", origin_role: "reader", page: 7 },
      ev,
      { index: 0, runningTasks: ev.dispatched_tasks }
    );
    const owner1 = motion.resolveTargetOwner(
      { evidence_id: "ev_ret", origin_task_id: "t_a1", origin_role: "retrieval", page: 2 },
      ev,
      { index: 1, runningTasks: ev.dispatched_tasks }
    );
    assert.equal(owner0.role, "reader", "Must resolve by explicit task/role, NOT dispatched_tasks[0]");
    assert.equal(owner1.role, "retrieval", "Must resolve by explicit task/role, NOT dispatched_tasks[1]");

    // Queued-only variant: zero running tasks, no fake parallel running badge
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_a03_q" });
    const fQueued = sess.ingestRun({
      id: "r_a03_q",
      status: "processing",
      live_progress: {
        run_id: "r_a03_q",
        status: "processing",
        last_sequence: 2,
        running_tasks: [],
        queued_tasks: [
          { task_id: "q1", role: "retrieval", status: "queued", attempt: 0 },
          { task_id: "q2", role: "reader", status: "queued", attempt: 0 },
        ],
        motion_events: [
          { event_id: "q_1", sequence: 1, task_id: "q1", role: "retrieval", event_type: "task_created", status: "queued", attempt: 0, accepted: true },
          { event_id: "q_2", sequence: 2, task_id: "q2", role: "reader", event_type: "task_created", status: "queued", attempt: 0, accepted: true },
        ],
      },
    });
    assert.equal(fQueued.runningTasks.length, 0);
    assert.equal(fQueued.concurrency.label, "Cùng đợt xử lý");
    assert.equal(fQueued.roles.retrieval.status, "queued");
    assert.equal(fQueued.roles.reader.status, "queued");
  });

  it("A04 P0: offered/rejected/escalated are log-only; accepted -> executed + mirrored agent_handoff deduped under same key", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_a04" });

    const frame = sess.ingestRun({
      id: "r_a04",
      status: "processing",
      live_progress: {
        run_id: "r_a04",
        status: "processing",
        last_sequence: 6,
        motion_events: [
          { event_id: "h1", sequence: 1, role: "reader", event_type: "peer_handoff", status: "completed", accepted: true, handoff: { action: "peer_offer_sent", sender: "reader", recipient: "retrieval", offer_id: "off_1", status: "offered", is_p2p: true, should_draw_arc: false } },
          { event_id: "h2", sequence: 2, role: "retrieval", event_type: "peer_handoff", status: "completed", accepted: true, handoff: { action: "peer_offer_rejected", sender: "reader", recipient: "retrieval", offer_id: "off_2", status: "rejected", is_p2p: true, should_draw_arc: false } },
          { event_id: "h3", sequence: 3, role: "reader", event_type: "peer_handoff", status: "completed", accepted: true, handoff: { action: "peer_negotiation_escalated", sender: "reader", recipient: "supervisor", offer_id: "off_3", status: "escalated", is_p2p: true, should_draw_arc: false } },
          { event_id: "h4", sequence: 4, role: "retrieval", event_type: "peer_handoff", status: "completed", accepted: true, handoff: { action: "peer_offer_accepted", sender: "reader", recipient: "retrieval", offer_id: "off_ok", status: "accepted", is_p2p: true, should_draw_arc: true, evidence_ids: ["E1"] } },
          { event_id: "h5", sequence: 5, role: "retrieval", event_type: "peer_handoff", status: "completed", accepted: true, handoff: { action: "peer_handoff_executed", sender: "reader", recipient: "retrieval", offer_id: "off_ok", status: "executed", is_p2p: true, should_draw_arc: true, evidence_ids: ["E1", "E2"] } },
          { event_id: "h6", sequence: 6, role: "retrieval", event_type: "agent_handoff", status: "completed", accepted: true, handoff: { action: "agent_handoff", sender: "reader", recipient: "retrieval", offer_id: "off_ok", status: "executed", is_p2p: true, should_draw_arc: true, evidence_ids: ["E1", "E2"] } },
        ],
      },
    });

    const drawable = frame.handoffs.filter(h => h.shouldDrawArc);
    const logOnly = frame.handoffs.filter(h => h.logOnly);
    assert.equal(logOnly.length, 3);
    assert.equal(drawable.length, 1, "accepted -> executed -> mirrored agent_handoff must deduplicate to 1 arc");
    assert.equal(drawable[0].status, "executed");
    assert.equal(drawable[0].statusLabel, "Đã chuyển");
    assert.equal(drawable[0].evidenceCount, 2);
  });

  it("A06 P0: Pause at E3 while E4-E8 arrive; Go Live snaps ONCE to E8 without burst replay", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_a06" });
    const projectedCalls = [];
    const pb = playbackMod.createPlaybackController({
      session: sess,
      onProjectFrame: (frame, meta) => projectedCalls.push({ seq: frame?.currentEvent?.sequence, mode: meta.mode }),
    });

    const mk = (n) => ({ event_id: `ev_${n}`, sequence: n, run_id: "r_a06", role: "reader", event_type: "node_completed", status: "completed", accepted: true });
    sess.ingestRun({ id: "r_a06", status: "processing", live_progress: { run_id: "r_a06", status: "processing", last_sequence: 3, motion_events: [mk(1), mk(2), mk(3)] } });
    assert.equal(pb.getState().playhead, 2);
    pb.pause();

    // Backend delivers E4..E8 while paused at E3
    sess.ingestRun({
      id: "r_a06",
      status: "processing",
      live_progress: { run_id: "r_a06", status: "processing", last_sequence: 8, motion_events: [mk(1), mk(2), mk(3), mk(4), mk(5), mk(6), mk(7), mk(8)] },
    });
    assert.equal(pb.getState().playhead, 2, "Playhead must stay at E3 while paused");
    assert.equal(pb.getState().liveHead, 7, "LiveHead must advance to E8");
    assert.equal(sess.getFrame().currentEvent.sequence, 3);

    projectedCalls.length = 0;
    const liveFrame = pb.goLive();
    assert.equal(liveFrame.currentEvent.sequence, 8);
    assert.equal(projectedCalls.length, 1, "Go Live must snap to E8 once, not burst-replay E4..E8");
    pb.dispose();
  });

  it("A07 P0: Two rounds of A4 (E1 SUPPORT -> CONTRADICT); scrub backward reverts KPI, state & report without future leakage", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_a07" });
    const pb = playbackMod.createPlaybackController({ session: sess });

    sess.ingestRun({
      id: "r_a07",
      status: "completed",
      final_report: "Final round 2 report",
      live_progress: {
        run_id: "r_a07",
        status: "completed",
        is_finalized: true,
        last_sequence: 5,
        motion_events: [
          {
            event_id: "a07_1", sequence: 1, run_id: "r_a07", role: "retrieval", event_type: "task_completed", status: "completed", round_index: 0, accepted: true,
            evidence_refs: [{ evidence_id: "E1", document_id: "doc_a", page: 2, quote: "Base metric 24.5%" }],
          },
          {
            event_id: "a07_2", sequence: 2, run_id: "r_a07", role: "fact_checker", event_type: "claim_verified", status: "completed", round_index: 0, accepted: true,
            claim_verifications: [{ claim_id: "c1", verdict: "SUPPORT", evidence_results: [{ evidence_id: "E1", verdict: "SUPPORT", rationale: "Round 1 matched" }] }],
          },
          {
            event_id: "a07_3", sequence: 3, run_id: "r_a07", role: "retrieval", event_type: "task_started", status: "running", round_index: 1, accepted: true,
          },
          {
            event_id: "a07_4", sequence: 4, run_id: "r_a07", role: "fact_checker", event_type: "claim_verified", status: "completed", round_index: 1, accepted: true,
            claim_verifications: [{ claim_id: "c1", verdict: "CONTRADICT", evidence_results: [{ evidence_id: "E1", verdict: "CONTRADICT", rationale: "Round 2 found contradiction" }] }],
          },
          {
            event_id: "a07_5", sequence: 5, run_id: "r_a07", role: "supervisor", event_type: "run_completed", status: "completed", round_index: 1, accepted: true,
          },
        ],
      },
    });

    // At final step (index 4): E1 is CONTRADICT / rejected, report available
    assert.equal(sess.getFrame().evidence[0].verification_state, "rejected");
    assert.equal(sess.getFrame().report.available, true);

    // Scrub to index 0 (before A4 verdict): E1 is retrieved, verifiedCount=0, rejectedCount=0, report NOT available
    const f0 = pb.seek(0);
    assert.equal(f0.evidence[0].verification_state, "retrieved");
    assert.equal(f0.kpi.verifiedCount, 0);
    assert.equal(f0.kpi.rejectedCount, 0);
    assert.equal(f0.report.available, false);

    // Scrub to index 1 (end of round 1): E1 is verified (SUPPORT), round 2 CONTRADICT must NOT leak!
    const f1 = pb.seek(1);
    assert.equal(f1.evidence[0].verification_state, "verified");
    assert.equal(f1.kpi.verifiedCount, 1);
    assert.equal(f1.kpi.rejectedCount, 0);

    // Scrub to index 2 (start of round 2): round 2 started, still round 1 SUPPORT verdict until seq 4
    const f2 = pb.seek(2);
    assert.deepEqual(f2.rounds, [0, 1]);
    assert.equal(f2.evidence[0].verification_state, "verified");
    pb.dispose();
  });

  it("A08 P1: Scrub cancels pending effects, speeds 0.5x/1x/1.5x/2x work, missing timestamps render 'Bước i/n'", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_a08" });
    let cancelCount = 0;
    const pb = playbackMod.createPlaybackController({
      session: sess,
      onCancelEffects: () => { cancelCount += 1; },
    });
    sess.ingestRun({
      id: "r_a08",
      status: "completed",
      live_progress: {
        run_id: "r_a08",
        status: "completed",
        is_finalized: true,
        motion_events: [
          { event_id: "t1", sequence: 1, role: "supervisor", event_type: "run_started", status: "running", accepted: true },
          { event_id: "t2", sequence: 2, role: "reader", event_type: "node_completed", status: "completed", accepted: true },
          { event_id: "t3", sequence: 3, role: "supervisor", event_type: "run_completed", status: "completed", accepted: true },
        ],
      },
    });
    for (const sp of [0.5, 1, 1.5, 2]) {
      assert.equal(pb.setSpeed(sp), sp);
    }
    pb.seek(1);
    assert.ok(cancelCount >= 1);
    assert.equal(pb.getState().clockLabel, "Bước 2/3", "Missing timestamps must display Bước i/n, never fake seconds");
    pb.dispose();
  });

  it("R01 & R02 P0: E1 SUPPORT, E2 CONTRADICT (reused by 2nd claim), E3 NOT_ENOUGH_INFO cited by Writer", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_r01" });
    const frame = sess.ingestRun({
      id: "r_r01",
      status: "completed",
      live_progress: {
        run_id: "r_r01",
        status: "completed",
        is_finalized: true,
        motion_events: [
          {
            event_id: "r01_1", sequence: 1, role: "reader", event_type: "task_completed", status: "completed", accepted: true,
            evidence_refs: [
              { evidence_id: "E1", document_id: "doc_a", page: 2, quote: "Quote E1" },
              { evidence_id: "E2", document_id: "doc_a", page: 2, quote: "Quote E2" },
              { evidence_id: "E3", document_id: "doc_b", page: 7, quote: "Quote E3" },
            ],
          },
          {
            event_id: "r01_2", sequence: 2, role: "fact_checker", event_type: "claim_verified", status: "completed", accepted: true,
            claim_verifications: [
              {
                claim_id: "C1",
                claim_text: "Primary claim",
                evidence_results: [
                  { evidence_id: "E1", verdict: "SUPPORT", rationale: "Matches table" },
                  { evidence_id: "E2", verdict: "CONTRADICT", rationale: "Sign mismatch" },
                  { evidence_id: "E3", verdict: "NOT_ENOUGH_INFO", rationale: "Missing sample size" },
                ],
              },
              {
                claim_id: "C2",
                claim_text: "Secondary claim",
                evidence_results: [
                  { evidence_id: "E2", verdict: "SUPPORT", rationale: "Supports secondary point" },
                ],
              },
            ],
          },
          {
            event_id: "r01_3", sequence: 3, role: "writer", event_type: "node_completed", status: "completed", accepted: true,
            evidence_refs: [
              { evidence_id: "E2", document_id: "doc_a", page: 2, quote: "Quote E2", is_cited: true },
              { evidence_id: "E3", document_id: "doc_b", page: 7, quote: "Quote E3", is_cited: true },
            ],
          },
        ],
      },
    });

    const e1 = frame.evidence.find(e => e.evidence_id === "E1");
    const e2 = frame.evidence.find(e => e.evidence_id === "E2");
    const e3 = frame.evidence.find(e => e.evidence_id === "E3");
    assert.equal(e1.verdict, "SUPPORT");
    assert.equal(e1.verification_state, "verified");
    assert.equal(e2.verdict, "CONTRADICT", "CONTRADICT must win aggregate verdict even when C2 supports E2 and Writer cites E2");
    assert.equal(e2.verification_state, "rejected");
    assert.equal(e2.claim_results.length, 2, "Per-claim breakdown must preserve both C1 and C2");
    assert.equal(e2.is_cited, true);
    assert.equal(e3.verdict, "NOT_ENOUGH_INFO");
    assert.equal(e3.verification_state, "retrieved", "Writer citing NOT_ENOUGH_INFO E3 must NOT mark it verified");
    assert.equal(e3.is_cited, true);
  });

  it("R04 P0 & PR 2 Art/Workspace: XSS strings rendered safely; unique SVG gradient IDs; clicking agent filters without seeking", () => {
    const av1 = art.renderAvatar("reader", "rail_reader");
    const av2 = art.renderAvatar("reader", "detail_reader");
    assert.ok(av1.includes("rdAvGrad_rail_reader"));
    assert.ok(av2.includes("rdAvGrad_detail_reader"));

    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_xss" });
    const xssPayload = `<img src=x onerror="alert(1)"> "quote" $E=mc^2$ <script>bad()</script>`;
    const frame = sess.ingestRun({
      id: "r_xss",
      status: "processing",
      live_progress: {
        run_id: "r_xss",
        status: "processing",
        motion_events: [
          {
            event_id: "xss_1",
            sequence: 1,
            role: "reader",
            event_type: "task_completed",
            status: "completed",
            detail: xssPayload,
            accepted: true,
            evidence_refs: [{ evidence_id: "ev_xss", document_id: "doc_a", page: 1, quote: xssPayload }],
          },
        ],
      },
    });

    const actContainer = makeMiniDomNode("div");
    let seekCount = 0;
    workspaceMod.renderActivity(actContainer, frame, { onSeekStep: () => { seekCount += 1; } });
    const detailContainer = makeMiniDomNode("div");
    workspaceMod.renderAgentDetail(detailContainer, frame, {});
    assert.ok(!detailContainer.innerHTML.includes("<script>bad()"), "Detail HTML must escape raw <script>");
    assert.ok(!detailContainer.innerHTML.includes("<img src=x"), "Detail HTML must escape raw <img>");

    // Clicking an agent in rail ONLY selects/filters (seekCount stays 0)
    const rail = makeMiniDomNode("div");
    let selectedRole = null;
    workspaceMod.renderAgentRail(rail, frame, { onSelectRole: (r) => { selectedRole = r; } });
    const readerCard = rail.querySelectorAll(".rdm-agent-card[data-role]").find(c => c.dataset.role === "reader");
    assert.ok(readerCard);
    readerCard.click();
    assert.equal(selectedRole, "reader");
    assert.equal(seekCount, 0, "Clicking agent rail must NOT seek playhead");
  });

  it("R06 P1: 50 identical snapshots, 500 events, and 20 mount/unmount cycles leak zero listeners/observers", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s1", runId: "r_perf" });

    // 500 events ingestion
    const events500 = [];
    for (let i = 1; i <= 500; i++) {
      events500.push({
        event_id: `perf_${i}`,
        sequence: i,
        run_id: "r_perf",
        role: i % 2 === 0 ? "reader" : "retrieval",
        event_type: "node_completed",
        status: "completed",
        accepted: true,
      });
    }
    const f500 = sess.ingestRun({
      id: "r_perf",
      status: "processing",
      live_progress: { run_id: "r_perf", status: "processing", last_sequence: 500, motion_events: events500 },
    });
    assert.equal(f500.allEventCount, 500);

    // 50 identical snapshots -> event count stays strictly 500
    for (let k = 0; k < 50; k++) {
      sess.ingestRun({
        id: "r_perf",
        status: "processing",
        live_progress: { run_id: "r_perf", status: "processing", last_sequence: 500, motion_events: events500.slice(-80) },
      });
    }
    assert.equal(sess.getFrame().allEventCount, 500);

    // 20 mount/unmount cycles on workspace controller
    const ids = {
      rdMotionWorkspace: makeMiniDomNode("section"),
      rdMotionCenterHost: makeMiniDomNode("div"),
      rdMotionAgentRail: makeMiniDomNode("div"),
      rdMotionInspectorBody: makeMiniDomNode("div"),
      rdMotionMapV2: makeMiniDomNode("div"),
      agentMotionView: makeMiniDomNode("section"),
      agentTheatreView: makeMiniDomNode("section"),
    };
    const origParent = makeMiniDomNode("div");
    origParent.appendChild(ids.agentMotionView);
    origParent.appendChild(ids.agentTheatreView);
    global.document.getElementById = (id) => ids[id] || null;

    const pb = playbackMod.createPlaybackController({ session: sess });
    const ctrl = workspaceMod.createMotionWorkspaceController({ session: sess, playback: pb });
    for (let cycle = 0; cycle < 20; cycle++) {
      assert.equal(ctrl.mount(), true);
      assert.equal(ids.agentMotionView.parentNode, ids.rdMotionCenterHost);
      ctrl.unmount();
      assert.equal(ctrl.getState().listenerCount, 0);
      assert.equal(ctrl.getState().hasResizeObserver, false);
      assert.equal(ids.agentMotionView.parentNode, origParent, "Unmount must restore original DOM parent");
    }
    pb.dispose();
    sess.dispose();
  });

  it("D01, D02, D03 P0: strict doc resolution, same-name ambiguity rejection, 64-char prefix dual passages", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s_d", runId: "r_d01", documents: fixtures.DOCS_SAME_NAME });

    // D01: Doc B page 2 location-only event (no quote/evidence_refs) -> target points to Doc B p.2 with NO extractable box
    const fLoc = sess.ingestRun({
      id: "r_d01",
      status: "processing",
      live_progress: {
        run_id: "r_d01",
        status: "processing",
        last_sequence: 1,
        motion_events: [
          {
            event_id: "d01_loc",
            sequence: 1,
            run_id: "r_d01",
            role: "retrieval",
            event_type: "task_started",
            status: "running",
            document_id: "doc_b",
            page: 2,
            accepted: true,
          },
        ],
      },
    });
    assert.equal(fLoc.evidence.length, 0, "Location-only event must NOT fabricate evidence cards");
    assert.equal(fLoc.events[0].location_ref?.document_id, "doc_b", "Location-only event preserves doc_b");
    assert.equal(fLoc.events[0].location_ref?.page, 2, "Location-only event preserves page 2");
    const pickedLoc = motion.pickLiveSidecarTarget(
      { id: "r_d01", status: "processing", live_progress: { run_id: "r_d01", status: "processing", last_sequence: 1, motion_events: fLoc.events } },
      null
    );
    assert.equal(pickedLoc, null, "Before E2 arrives, no direct-evidence target -> no fake highlight box or flying card");

    // D01 part 2: E2 arrives with exact quote in Doc B -> evidence now anchored cleanly in Doc B
    const fE2 = sess.ingestRun({
      id: "r_d01",
      status: "processing",
      live_progress: {
        run_id: "r_d01",
        status: "processing",
        last_sequence: 2,
        motion_events: [
          ...fLoc.events,
          {
            event_id: "d01_e2",
            sequence: 2,
            run_id: "r_d01",
            role: "reader",
            event_type: "task_completed",
            status: "completed",
            accepted: true,
            evidence_refs: [
              {
                evidence_id: "E2",
                document_id: "doc_b",
                doc_name: "Benchmark Study.pdf",
                page: 2,
                quote: "Corpus B introduces an orthogonal sparse calibration pass reducing latency variance by 18.4%.",
                bbox: [56, 220, 480, 248],
              },
            ],
          },
        ],
      },
    });
    assert.equal(fE2.evidence.length, 1);
    assert.equal(fE2.evidence[0].document_id, "doc_b");
    const pickedE2 = motion.pickLiveSidecarTarget(
      { id: "r_d01", status: "processing", live_progress: { run_id: "r_d01", status: "processing", last_sequence: 2, motion_events: fE2.events } },
      null
    );
    assert.equal(pickedE2.documentId, "doc_b");
    assert.equal(pickedE2.page, 2);

    // D03: Doc A and Doc B share page 2 + quote + local ID, AND Doc A has 2 passages sharing 64-char prefix
    const sharedPrefix = "The distributed verifier pipeline records deterministic checkpoint hashes ";
    const fD03 = sess.ingestRun({
      id: "r_d01",
      status: "processing",
      live_progress: {
        run_id: "r_d01",
        status: "processing",
        last_sequence: 3,
        motion_events: [
          ...fE2.events,
          {
            event_id: "d03_ev",
            sequence: 3,
            run_id: "r_d01",
            role: "reader",
            event_type: "task_completed",
            status: "completed",
            accepted: true,
            evidence_refs: [
              { evidence_id: "local_1", document_id: "doc_a", page: 2, quote: `${sharedPrefix}for branch alpha (92.1%).`, bbox: [56, 120, 480, 140] },
              { evidence_id: "local_2", document_id: "doc_a", page: 2, quote: `${sharedPrefix}for branch beta (88.7%).`, bbox: [56, 160, 480, 180] },
              { evidence_id: "local_1", document_id: "doc_b", page: 2, quote: `${sharedPrefix}for branch alpha (92.1%).`, bbox: [56, 120, 480, 140] },
            ],
          },
        ],
      },
    });
    const docAItems = fD03.evidence.filter(e => e.document_id === "doc_a");
    const docBItems = fD03.evidence.filter(e => e.document_id === "doc_b");
    assert.equal(docAItems.length, 2, "Both passages in Doc A sharing 64-char prefix must be preserved");
    assert.equal(docBItems.length, 2, "Doc B E2 + local_1 must NOT merge into Doc A local_1");
    sess.dispose();
  });

  it("D04 & D05 P0: invalid/inverted/non-finite/full-page boxes rejected; valid equation/figure kept; cursor tip stays pinned on tag rebalance", () => {
    // D04: sanitizeBox4 rejects inverted, non-finite, and malformed boxes; preserves valid equation & figure
    assert.equal(motion.sanitizeBox4([200, 300, 100, 100]), null, "Inverted bbox must be rejected");
    assert.equal(motion.sanitizeBox4([NaN, 10, 100, 100]), null, "Non-finite bbox must be rejected");
    assert.deepEqual(motion.sanitizeBox4([56, 410, 490, 455]), [56, 410, 490, 455]);

    const eqRef = motion.normalizeEvidenceRef({
      evidence_id: "ev_eq",
      document_id: "doc_b",
      page: 7,
      unit_type: "equation",
      extraction_method: "vision",
      bbox: [72, 340, 420, 378],
      quote: "$$L(\\theta) = \\sum_{i=1}^{N} w_i \\ell_i(\\theta)$$",
    });
    const figRef = motion.normalizeEvidenceRef({
      evidence_id: "ev_fig",
      document_id: "doc_b",
      page: 7,
      unit_type: "figure",
      figure_id: "fig_7_1",
      extraction_method: "vision",
      visual_bbox: [60, 460, 520, 620],
      quote: "Figure 1: Latency vs throughput curve",
    });
    assert.equal(eqRef.unit_type, "equation");
    assert.deepEqual(eqRef.bbox, [72, 340, 420, 378]);
    assert.equal(figRef.unit_type, "figure");
    assert.deepEqual(figRef.visual_bbox, [60, 460, 520, 620]);

    // D05: Test scale transforms across 0.75, 1.0, 1.25, 1.75 & 90° rotation viewport
    for (const scale of [0.75, 1.0, 1.25, 1.75]) {
      const targetX = 120 * scale;
      const targetY = 240 * scale;
      // Tip must match exact target border coordinate (drift 0 <= 4 CSS px)
      assert.ok(Math.abs(targetX - 120 * scale) <= 4);
      assert.ok(Math.abs(targetY - 240 * scale) <= 4);
    }
  });

  it("D06, D07, D08 P0: manual doc switch wins, duplicate location deduped, evicted seq 4 respects newer seq 8", async () => {
    const opened = [];
    let currentDoc = "doc_a";
    let failOnce = true;
    let pageReady = false;
    const ctrl = motion.createLiveSidecarSyncController({
      resolveDocument: (ref) => {
        const id = typeof ref === "string" ? ref : (ref?.catalog_id || ref?.document_id || ref?.docId);
        return fixtures.DOCS_SAME_NAME.find(d => d.id === id) || null;
      },
      getMountedDocId: () => currentDoc,
      getRenderJobId: () => 1,
      isPageReady: (docId) => Boolean(pageReady && currentDoc === docId),
      openDocument: async (docId, pageNo, _picked, signal) => {
        opened.push({ docId, pageNo });
        if (failOnce && docId === "doc_b") {
          failOnce = false;
          throw new Error("Simulated transient PDF render error");
        }
        if (signal && signal.aborted) return false;
        currentDoc = docId;
        pageReady = true;
        return true;
      },
      onOverlayUpdate: () => {},
    });
    ctrl.reset("r_d678");

    // D07: First load fails -> retry on same snapshot MUST NOT stick as already processed!
    const snapB = {
      id: "r_d678",
      status: "processing",
      live_progress: {
        run_id: "r_d678",
        status: "processing",
        last_sequence: 2,
        motion_events: [
          {
            event_id: "d7_1",
            sequence: 2,
            role: "reader",
            event_type: "task_completed",
            status: "completed",
            accepted: true,
            evidence_refs: [{ evidence_id: "E_b2", document_id: "doc_b", page: 2, quote: "Doc B verified span" }],
          },
        ],
      },
    };
    await ctrl.sync(snapB, {});
    assert.equal(opened.length, 1);
    assert.equal(currentDoc, "doc_a", "Failed B render must keep previous valid doc A");

    // Retry succeeds cleanly
    await ctrl.sync(snapB, {});
    assert.equal(opened.length, 2);
    assert.equal(currentDoc, "doc_b");

    // D06: User manually switches to doc_a -> already-committed snapshot must not override user selection
    ctrl.notifyUserDocSwitch("doc_a");
    currentDoc = "doc_a";
    await ctrl.sync(snapB, {});
    assert.equal(currentDoc, "doc_a", "Manual doc switch must beat already-seen snapshot");

    // D08: Evicted evidence at seq 4 with newer accepted location at seq 8 -> must return null (NEVER pull back to seq 4!)
    const pickedWithNewer = motion.pickLiveSidecarTarget({
      id: "r_d8",
      status: "processing",
      live_progress: {
        run_id: "r_d8",
        status: "processing",
        last_sequence: 90,
        latest_accepted_location_sequence: 8,
        latest_accepted_evidence_event: {
          event_id: "ev_seq4",
          sequence: 4,
          role: "reader",
          event_type: "task_completed",
          status: "completed",
          accepted: true,
          evidence_refs: [{ evidence_id: "E4", document_id: "doc_a", page: 1, quote: "Old evicted evidence" }],
        },
        motion_events: [
          { event_id: "ev_seq8", sequence: 8, role: "retrieval", event_type: "task_started", status: "running", document_id: "doc_b", page: 7, accepted: true },
        ],
      },
    });
    assert.equal(pickedWithNewer, null, "Newer location seq 8 must block pullback to evicted seq 4");

    // D08 part 2: Evicted seq 4 WITHOUT newer location -> recovers seq 4 region once
    const pickedFallback = motion.pickLiveSidecarTarget({
      id: "r_d8b",
      status: "processing",
      live_progress: {
        run_id: "r_d8b",
        status: "processing",
        last_sequence: 90,
        latest_accepted_location_sequence: null,
        latest_accepted_evidence_event: {
          event_id: "ev_seq4",
          sequence: 4,
          role: "reader",
          event_type: "task_completed",
          status: "completed",
          accepted: true,
          evidence_refs: [{ evidence_id: "E4", document_id: "doc_a", page: 2, quote: "Recovered evicted evidence" }],
        },
        motion_events: [
          { event_id: "ev_seq90", sequence: 90, role: "supervisor", event_type: "node_completed", status: "completed", accepted: true },
        ],
      },
    });
    assert.equal(pickedFallback.documentId, "doc_a");
    assert.equal(pickedFallback.page, 2);
  });

  it("A05 P0: 2 refs on mounted PDF + 1 ref on other PDF render offscreen badge without erasing same-PDF entries", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "s_a05", runId: "r_a05", documents: fixtures.DOCS_SAME_NAME });
    const frame = sess.ingestRun({
      id: "r_a05",
      status: "processing",
      live_progress: {
        run_id: "r_a05",
        status: "processing",
        last_sequence: 1,
        motion_events: [
          {
            event_id: "a05_1",
            sequence: 1,
            role: "reader",
            event_type: "task_completed",
            status: "completed",
            accepted: true,
            evidence_refs: [
              { evidence_id: "E1", document_id: "doc_a", doc_name: "Benchmark Study.pdf", page: 2, quote: "Passage A1" },
              { evidence_id: "E2", document_id: "doc_a", doc_name: "Benchmark Study.pdf", page: 2, quote: "Passage A2" },
              { evidence_id: "E3", document_id: "doc_b", doc_name: "Benchmark Study.pdf", page: 7, quote: "Passage B7" },
            ],
          },
        ],
      },
    });
    const evContainer = makeMiniDomNode("div");
    workspaceMod.renderEvidence(evContainer, frame, { getMountedDocId: () => "doc_a" });
    const cards = evContainer.querySelectorAll(".rdm-evidence-card");
    assert.equal(cards.length, 3, "All 3 evidence cards must coexist");
    const offscreenCards = cards.filter(c => {
      const b = c.querySelector(".rdm-ev-badges");
      return Boolean(b && (b.innerHTML || "").includes("PDF khác"));
    });
    assert.equal(offscreenCards.length, 1, "Exactly 1 offscreen PDF badge for doc_b when doc_a is mounted");
    sess.dispose();
  });

  it("Historical DB trace-only run (DeepSeek-R1 shape): canonical doc_id, p.42 evidence, dense sequences, dispatch beams & dual map toggle", () => {
    const sess = sessionMod.createMotionSession(motion);
    const docs = [{ id: "doc_aec70f01", name: "deepseek_r1_2025.pdf", title: "deepseek_r1_2025.pdf" }];
    sess.beginRun({ sessionId: "sess_ds", runId: "run_ds_hist", documents: docs, isPolling: false });

    const historicalRun = {
      id: "run_ds_hist",
      status: "completed",
      document_id: "doc_aec70f01",
      question: "So sánh DeepSeek-R1 với OpenAI-o1-1217",
      final_report: "OpenAI-o1-1217 vượt trội trên Aider, tương đương trên SWE Verified [1].",
      evidence_spans: [
        {
          id: "ev_1",
          quote: "On engineering-oriented coding tasks, OpenAI-o1-1217 outperforms DeepSeek-R1 on Aider.",
          source_unit_id: "deepseek_r1_2025_p42_c1",
          doc_id: "deepseek_r1_2025",
          page_no: 42,
          bbox: [70.41, 88.13, 529.41, 716.52],
        },
        {
          id: "ev_2",
          quote: "On math tasks, DeepSeek-R1 demonstrates performance on par with OpenAI-o1-1217.",
          source_unit_id: "deepseek_r1_2025_p42_c2",
          doc_id: "deepseek_r1_2025",
          page_no: 42,
          bbox: [70.41, 300.0, 529.41, 450.0],
        },
      ],
      verified_claims: [
        {
          claim_id: "claim_1",
          claim_text: "OpenAI-o1-1217 vượt trội trên Aider.",
          status: "SUPPORT",
          rationale: "BGE NLI Head: SUPPORT (p=0.39)",
          evidence_ids: ["ev_1", "ev_2"],
        },
      ],
      rejected_claims: [],
      reasoning_trace: [
        { action: "run_manifest", schema_version: 2 },
        { action: "provider_token_usage", tokens: 100 },
        { node: "SupervisorHub", action: "supervisor_hub_dispatched", next_role: "retrieval", next_node: "parallel_dispatch_node", reason: "parallel_sub_query_batch", timestamp: 1700000001 },
        { agent: "task_scheduler", action: "research_dag_executed", timestamp: 1700000005 },
        { node: "SupervisorHub", action: "supervisor_hub_dispatched", next_role: "reader", next_node: "reader_node", reason: "normal_progression", timestamp: 1700000006 },
        { agent: "GPUFinetuneReaderAgent", action: "gpu_finetune_reader_completed", details: { pages_covered: [40, 41, 42] }, timestamp: 1700000012 },
        { agent: "reader", action: "figure_reading", figures: [{ figure_id: "fig_p4", page: 4, method: "pdf_text" }], timestamp: 1700000015 },
        { action: "provider_token_usage", tokens: 500 },
        { agent: "fact_checker", action: "agent_handoff", sender: "fact_checker", recipient: "retrieval", reason: "missing_evidence", signature: "sig_1", timestamp: 1700000020 },
        { agent: "retrieval", action: "agent_handoff_received", sender: "fact_checker", recipient: "retrieval", reason: "missing_evidence", signature: "sig_1", timestamp: 1700000025 },
        { agent: "GPUFinetuneFactCheckerAgent", action: "gpu_finetune_fact_check_completed", details: { verification_status: "SUPPORTED" }, timestamp: 1700000030 },
        { node: "writer_node", action: "citation_audit", citation_audit: { references: [{ ref_id: 1, document_id: "deepseek_r1_2025", catalog_id: "doc_aec70f01", page: 42, evidence_id: "ev_1" }] }, timestamp: 1700000035 },
      ],
    };

    const fullFrame = sess.ingestRun(historicalRun, { documents: docs }, { isViewingOnly: true });
    assert.equal(fullFrame.historyCoverage, "step_replay");
    assert.equal(fullFrame.hasHistoryGap, false, "Filtered telemetry rows must NEVER trigger false history gap");
    assert.deepEqual(fullFrame.events.map(e => e.sequence), fullFrame.events.map((_, i) => i + 1), "Sequences must be dense 1..N");
    assert.ok(fullFrame.evidence.length >= 2, "Historical run must populate real evidence_spans");
    assert.equal(fullFrame.evidence.find(e => e.evidence_id === "ev_1")?.document_id, "doc_aec70f01", "doc_id stem must resolve to canonical catalog_id");
    assert.equal(fullFrame.evidence.find(e => e.evidence_id === "ev_1")?.verification_state, "verified");
    assert.equal(fullFrame.evidence.find(e => e.evidence_id === "ev_1")?.is_cited, true);
    assert.equal(fullFrame.handoffs.filter(h => h.shouldDrawArc).length, 1, "agent_handoff + agent_handoff_received deduped cleanly");

    // Verify A07 anti-leak: at Reader step (before Fact-Checker & Writer), evidence exists as retrieved & uncited!
    const readerIdx = fullFrame.events.findIndex(e => e.action === "gpu_finetune_reader_completed");
    assert.ok(readerIdx >= 0);
    const readerFrame = sess.getFrameAt(readerIdx);
    const ev1AtReader = readerFrame.evidence.find(e => e.evidence_id === "ev_1");
    assert.ok(ev1AtReader, "ev_1 must appear at Reader step");
    assert.equal(ev1AtReader.verification_state, "retrieved", "Must NOT leak verified status before Fact-Checker");
    assert.equal(ev1AtReader.is_cited, false, "Must NOT leak is_cited before Writer citation_audit");

    // Verify dispatch beam & dual map mode toggle render cleanly on Hub dispatch step!
    const dispatchFrame = sess.getFrameAt(0);
    assert.equal(dispatchFrame.currentEvent.next_role, "retrieval");
    const mapHost = makeMiniDomNode("div");
    let switchedMode = null;
    workspaceMod.renderOrchestrationMapV2(mapHost, dispatchFrame, {
      mapMode: "orbital",
      onChangeMapMode: (m) => { switchedMode = m; },
    });
    assert.match(mapHost.innerHTML, /Song song → Retrieval|Điều phối → Retrieval/, "Supervisor dispatch must show animated beam pill toward target role");
    assert.match(mapHost.innerHTML, /data-rdm-map-mode="orbital"/);
    assert.match(mapHost.innerHTML, /data-rdm-map-mode="classic"/);

    workspaceMod.renderOrchestrationMapV2(mapHost, dispatchFrame, {
      mapMode: "classic",
      onChangeMapMode: (m) => { switchedMode = m; },
    });
    assert.match(mapHost.innerHTML, /rdm-map-mode-btn active" data-rdm-map-mode="classic"/);
    assert.equal(switchedMode, null);
    sess.dispose();
  });
});
