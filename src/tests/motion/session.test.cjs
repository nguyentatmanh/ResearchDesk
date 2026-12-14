"use strict";

const { describe, it } = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const motion = require(path.resolve(__dirname, "../../web/assets/js/agent-motion.js"));
const sessionMod = require(path.resolve(__dirname, "../../web/assets/js/motion-session.js"));
const fixtures = require("./fixtures.cjs");

describe("PR 1 — Motion Data Contract & Shared Session Store (S01–S08)", () => {
  it("S01 P0: duplicate event across two polls + live_progress.events + trace yields 1 row, 1 card, 1 effect", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "sess_r1", runId: "run_r1", documents: fixtures.DOCS_SAME_NAME });

    const ev = {
      event_id: "ev_s01_1",
      sequence: 2,
      run_id: "run_r1",
      task_id: "t_ret_1",
      role: "retrieval",
      event_type: "task_completed",
      status: "completed",
      round_index: 0,
      attempt: 1,
      accepted: true,
      detail: "Retrieved passage A",
      evidence_refs: [
        {
          evidence_id: "E1",
          document_id: "doc_a",
          catalog_id: "doc_a",
          doc_name: "Benchmark Study.pdf",
          page: 2,
          quote: fixtures.SHARED_P2_QUOTE,
          unit_type: "text",
          role: "retrieval",
          is_cited: false,
        },
      ],
    };

    const poll1 = fixtures.makeBaseRun({
      reasoning_trace: [{ agent: "retrieval", action: "node_completed", live_pdf_snapshot: ev }],
      live_progress: {
        run_id: "run_r1",
        status: "processing",
        last_sequence: 2,
        running_tasks: [],
        motion_events: [ev],
        events: [{ ...ev, detail: "Legacy mirror copy" }],
      },
    });
    const frame1 = sess.ingestRun(poll1, fixtures.SESSION_META_R1);

    let effectPlayCount = 0;
    const playOnce = (f) => {
      for (const e of f.acceptedEvents) {
        if (sess.markEffectPlayed("pdf", `${f.runId}:${e.event_id}`)) {
          effectPlayCount += 1;
        }
      }
    };
    playOnce(frame1);

    // Poll 2 delivers same event_id with enriched detail
    const poll2 = fixtures.makeBaseRun({
      live_progress: {
        run_id: "run_r1",
        status: "processing",
        last_sequence: 2,
        running_tasks: [],
        motion_events: [{ ...ev, detail: "Retrieved passage A (enriched metadata)" }],
        events: [{ ...ev }],
      },
    });
    const frame2 = sess.ingestRun(poll2, fixtures.SESSION_META_R1);
    playOnce(frame2);

    assert.equal(frame2.timelineRows.length, 1);
    assert.equal(frame2.timelineRows[0].event_id, "ev_s01_1");
    assert.equal(frame2.evidence.length, 1);
    assert.equal(effectPlayCount, 1, "Enriched duplicate event must NOT re-trigger animation effect");
    assert.match(frame2.events[0].detail, /enriched metadata/);
  });

  it("S02 P0: out-of-order sequences 9, 11, 10 + stale poll last_sequence=9 stay ordered & gap clears", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "sess_r1", runId: "run_r1", documents: fixtures.DOCS_SAME_NAME });

    const mkEv = (seq, page, quote) => ({
      event_id: `ev_seq_${seq}`,
      sequence: seq,
      run_id: "run_r1",
      role: "reader",
      event_type: "node_completed",
      status: "completed",
      round_index: 0,
      attempt: 1,
      accepted: true,
      evidence_refs: [
        {
          evidence_id: `ev_ref_${seq}`,
          document_id: "doc_a",
          catalog_id: "doc_a",
          doc_name: "Benchmark Study.pdf",
          page,
          quote,
        },
      ],
    });

    const f1 = sess.ingestRun(
      fixtures.makeBaseRun({
        live_progress: {
          run_id: "run_r1",
          status: "processing",
          last_sequence: 11,
          running_tasks: [],
          motion_events: [mkEv(9, 1, "Quote 9"), mkEv(11, 3, "Quote 11")],
        },
      }),
      fixtures.SESSION_META_R1
    );
    assert.equal(f1.hasHistoryGap, true);
    assert.deepEqual(f1.missingSequences, [10]);
    assert.equal(f1.latestEvidenceEvent.sequence, 11);

    // Receive missing seq 10 + stale poll reporting last_sequence=9
    const f2 = sess.ingestRun(
      fixtures.makeBaseRun({
        live_progress: {
          run_id: "run_r1",
          status: "processing",
          last_sequence: 9,
          running_tasks: [],
          motion_events: [mkEv(10, 2, "Quote 10"), mkEv(9, 1, "Quote 9")],
        },
      }),
      fixtures.SESSION_META_R1
    );

    assert.deepEqual(f2.events.map(e => e.sequence), [9, 10, 11]);
    assert.equal(f2.hasHistoryGap, false, "Gap warning must disappear once seq 10 arrives");
    assert.equal(f2.lastSequence, 11, "Stale last_sequence=9 must not roll back lastSequence=11");
    assert.equal(f2.latestEvidenceEvent.sequence, 11, "Current PDF/evidence target must remain seq 11");
  });

  it("S03 P0: task_created(0) -> task_started(1) -> task_timed_out(will_retry=true) -> task_retried(2)", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "sess_r1", runId: "run_r1", documents: fixtures.DOCS_SAME_NAME });

    const evs = [
      { event_id: "e1", sequence: 1, run_id: "run_r1", task_id: "t1", role: "reader", event_type: "task_created", status: "queued", attempt: 0, round_index: 0, accepted: true },
      { event_id: "e2", sequence: 2, run_id: "run_r1", task_id: "t1", role: "reader", event_type: "task_started", status: "running", attempt: 1, round_index: 0, accepted: true },
      { event_id: "e3", sequence: 3, run_id: "run_r1", task_id: "t1", role: "reader", event_type: "task_timed_out", status: "timed_out", attempt: 1, will_retry: true, round_index: 0, accepted: true },
    ];
    const fCreated = sess.ingestRun(
      fixtures.makeBaseRun({ live_progress: { run_id: "run_r1", status: "processing", last_sequence: 1, motion_events: [evs[0]] } }),
      fixtures.SESSION_META_R1
    );
    assert.equal(fCreated.events[0].attempt, 0, "Attempt 0 must be preserved (never turned into 1)");
    assert.equal(fCreated.roles.reader.status, "queued");

    const fTimedOut = sess.ingestRun(
      fixtures.makeBaseRun({ live_progress: { run_id: "run_r1", status: "processing", last_sequence: 3, motion_events: evs } }),
      fixtures.SESSION_META_R1
    );
    assert.equal(fTimedOut.waitingRetryTasks.length, 1);
    assert.equal(fTimedOut.roles.reader.status, "waiting_retry");
    assert.notEqual(fTimedOut.timelineRows.find(r => r.attempt === 1)?.phase, "failed");

    const fRetried = sess.ingestRun(
      fixtures.makeBaseRun({
        live_progress: {
          run_id: "run_r1",
          status: "processing",
          last_sequence: 4,
          motion_events: [
            ...evs,
            { event_id: "e4", sequence: 4, run_id: "run_r1", task_id: "t1", role: "reader", event_type: "task_retried", status: "retrying", attempt: 2, round_index: 0, accepted: true },
          ],
        },
      }),
      fixtures.SESSION_META_R1
    );
    assert.equal(fRetried.runningTasks.length, 1);
    assert.equal(fRetried.runningTasks[0].attempt, 2);
    assert.equal(fRetried.roles.reader.status, "running");
    assert.ok(fRetried.timelineRows.some(r => r.attempt === 1));
    assert.ok(fRetried.timelineRows.some(r => r.attempt === 2));
  });

  it("S04 P0: late task_completed attempt 1 with accepted=false after attempt 2 never changes active role, PDF, or verdicts", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "sess_r1", runId: "run_r1", documents: fixtures.DOCS_SAME_NAME });

    const frame = sess.ingestRun(
      fixtures.makeBaseRun({
        live_progress: {
          run_id: "run_r1",
          status: "processing",
          last_sequence: 4,
          running_tasks: [{ task_id: "t_fc", role: "fact_checker", status: "running", attempt: 2, round_index: 0 }],
          motion_events: [
            { event_id: "fc_1", sequence: 1, run_id: "run_r1", task_id: "t_fc", role: "fact_checker", event_type: "task_started", status: "running", attempt: 1, round_index: 0, accepted: true },
            { event_id: "fc_2", sequence: 2, run_id: "run_r1", task_id: "t_fc", role: "fact_checker", event_type: "task_timed_out", status: "timed_out", attempt: 1, will_retry: true, round_index: 0, accepted: true },
            { event_id: "fc_3", sequence: 3, run_id: "run_r1", task_id: "t_fc", role: "fact_checker", event_type: "task_retried", status: "retrying", attempt: 2, round_index: 0, accepted: true },
            {
              event_id: "fc_late_1",
              sequence: 4,
              run_id: "run_r1",
              task_id: "t_fc",
              role: "fact_checker",
              event_type: "task_completed",
              status: "completed",
              attempt: 1,
              round_index: 0,
              accepted: false,
              evidence_refs: [{ evidence_id: "stale_ev", document_id: "doc_b", page: 7, quote: "Stale quote" }],
              verified_evidence_ids: ["stale_ev"],
            },
          ],
        },
      }),
      fixtures.SESSION_META_R1
    );

    assert.equal(frame.roles.fact_checker.status, "running");
    assert.equal(frame.latestAcceptedEvent.event_id, "fc_3");
    assert.equal(frame.latestEvidenceEvent, null);
    assert.equal(frame.evidence.length, 0, "accepted=false must not add evidence or verdict");
    assert.equal(frame.rejectedDiagnostics.length, 1);
    assert.equal(frame.rejectedDiagnostics[0].reason, "backend_rejected");
  });

  it("S05 P0: same task_id across round_index 0 -> 1 + valid node handoff after retry", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "sess_r1", runId: "run_r1", documents: fixtures.DOCS_SAME_NAME });

    const frame = sess.ingestRun(
      fixtures.makeBaseRun({
        live_progress: {
          run_id: "run_r1",
          status: "processing",
          last_sequence: 5,
          motion_events: [
            { event_id: "r0_s1", sequence: 1, run_id: "run_r1", task_id: "shared_task", role: "retrieval", event_type: "task_started", status: "running", attempt: 1, round_index: 0, accepted: true },
            { event_id: "r0_r2", sequence: 2, run_id: "run_r1", task_id: "shared_task", role: "retrieval", event_type: "task_retried", status: "retrying", attempt: 2, round_index: 0, accepted: true },
            { event_id: "r0_c2", sequence: 3, run_id: "run_r1", task_id: "shared_task", role: "retrieval", event_type: "task_completed", status: "completed", attempt: 2, round_index: 0, accepted: true },
            {
              event_id: "r0_handoff",
              sequence: 4,
              run_id: "run_r1",
              task_id: "shared_task",
              role: "fact_checker",
              event_type: "agent_handoff",
              status: "completed",
              attempt: 1,
              round_index: 0,
              accepted: true,
              handoff: { sender: "fact_checker", recipient: "retrieval", status: "executed", is_p2p: false, should_draw_arc: true, offer_id: "h_r0" },
            },
            { event_id: "r1_s1", sequence: 5, run_id: "run_r1", task_id: "shared_task", role: "retrieval", event_type: "task_started", status: "running", attempt: 1, round_index: 1, accepted: true },
          ],
        },
      }),
      fixtures.SESSION_META_R1
    );

    assert.deepEqual(frame.rounds, [0, 1]);
    assert.equal(frame.runningTasks.length, 1);
    assert.equal(frame.runningTasks[0].round_index, 1);
    assert.equal(frame.handoffs.length, 1, "Accepted node handoff after retry must be preserved");
    assert.equal(frame.handoffs[0].shouldDrawArc, true);
    const sharedRows = frame.timelineRows.filter(r => r.task_id === "shared_task");
    assert.ok(sharedRows.some(r => r.round_index === 0) && sharedRows.some(r => r.round_index === 1));
  });

  it("S06 P0: 100 events eviction + running_tasks authoritative truth (including empty array [])", () => {
    const sess = sessionMod.createMotionSession(motion);
    sess.beginRun({ sessionId: "sess_r1", runId: "run_r1", documents: fixtures.DOCS_SAME_NAME });

    const tailEvents = [];
    for (let seq = 21; seq <= 100; seq++) {
      tailEvents.push({
        event_id: `ev_buf_${seq}`,
        sequence: seq,
        run_id: "run_r1",
        task_id: `t_other_${seq}`,
        role: "reader",
        event_type: "node_completed",
        status: "completed",
        round_index: 0,
        attempt: 1,
        accepted: true,
      });
    }

    const fRunning = sess.ingestRun(
      fixtures.makeBaseRun({
        live_progress: {
          run_id: "run_r1",
          status: "processing",
          last_sequence: 100,
          running_tasks: [{ task_id: "long_task_1", role: "summarizer", status: "running", attempt: 1, round_index: 0 }],
          motion_events: tailEvents,
        },
      }),
      fixtures.SESSION_META_R1
    );
    assert.equal(fRunning.roles.summarizer.status, "running");
    assert.equal(fRunning.timelineRows.some(r => r.task_id === "long_task_1"), false, "Must not fabricate evicted start row");

    const fCleared = sess.ingestRun(
      fixtures.makeBaseRun({
        live_progress: {
          run_id: "run_r1",
          status: "processing",
          last_sequence: 101,
          running_tasks: [],
          motion_events: [
            ...tailEvents.slice(1),
            { event_id: "ev_buf_101", sequence: 101, run_id: "run_r1", role: "summarizer", event_type: "node_completed", status: "completed", round_index: 0, attempt: 1, accepted: true },
          ],
        },
      }),
      fixtures.SESSION_META_R1
    );
    assert.equal(fCleared.runningTasks.length, 0);
    assert.notEqual(fCleared.roles.summarizer.status, "running");
  });

  it("S07 P0: double normalization preserves unit_type=equation, extraction_method=vision, role, is_cited=false, bbox", () => {
    const rawRef = {
      evidence_id: "eq_1",
      source_unit_id: "vis_eq_7",
      document_id: "doc_b",
      catalog_id: "doc_b",
      doc_name: "Benchmark Study.pdf",
      page: 7,
      quote: "L(theta) = sum w_i",
      unit_type: "equation",
      extraction_method: "vision",
      role: "reader",
      origin_role: "reader",
      origin_task_id: "task_reader_7",
      is_cited: false,
      bbox: [70, 250, 520, 310],
      normalized_bbox: [0.12, 0.30, 0.87, 0.37],
      figure_id: "eq_fig_7",
    };
    const run1 = {
      id: "run_s07",
      status: "processing",
      motion_events: [
        {
          event_id: "ev_eq_1",
          sequence: 3,
          run_id: "run_s07",
          role: "reader",
          event_type: "task_completed",
          status: "completed",
          accepted: true,
          evidence_refs: [rawRef],
        },
      ],
    };
    const once = motion.normalizeMotionEvents(run1);
    const twice = motion.normalizeMotionEvents({ id: "run_s07", status: "processing", motion_events: once });

    const r1 = once[0].evidence_refs[0];
    const r2 = twice[0].evidence_refs[0];
    for (const r of [r1, r2]) {
      assert.equal(r.unit_type, "equation");
      assert.equal(r.extraction_method, "vision");
      assert.equal(r.role, "reader");
      assert.strictEqual(r.is_cited, false, "Explicit is_cited=false must NEVER be lost");
      assert.equal(r.evidence_id, "eq_1");
      assert.equal(r.source_unit_id, "vis_eq_7");
      assert.deepEqual(r.bbox, [70, 250, 520, 310]);
      assert.deepEqual(r.normalized_bbox, [0.12, 0.30, 0.87, 0.37]);
      assert.equal(r.figure_id, "eq_fig_7");
      assert.equal(r.origin_task_id, "task_reader_7");
    }
  });

  it("S08 P0: nested live_pdf_snapshot in trace keeps event_id, sequence, round_index, task_id, attempt, accepted", () => {
    const traceRun = {
      id: "run_s08",
      status: "completed",
      reasoning_trace: [
        {
          agent: "reader",
          action: "reader_completed",
          detail: "Outer description",
          live_pdf_snapshot: {
            event_id: "node-10",
            sequence: 10,
            run_id: "run_s08",
            round_index: 1,
            task_id: "a2",
            attempt: 2,
            accepted: true,
            role: "reader",
            event_type: "node_completed",
            status: "completed",
            targets: [
              { evidence_id: "ev_10", document_id: "doc_b", page: 7, quote: "Eq on p7", unit_type: "equation", is_cited: false },
            ],
          },
        },
      ],
    };

    const events = motion.normalizeMotionEvents(traceRun);
    assert.equal(events.length, 1);
    assert.equal(events[0].event_id, "node-10");
    assert.equal(events[0].sequence, 10);
    assert.equal(events[0].round_index, 1);
    assert.equal(events[0].task_id, "a2");
    assert.equal(events[0].attempt, 2);
    assert.strictEqual(events[0].accepted, true);
    assert.equal(events[0].evidence_refs[0].unit_type, "equation");
    assert.strictEqual(events[0].evidence_refs[0].is_cited, false);

    // Legacy trace missing new fields must not error and marks historyCoverage as step_replay
    const sess = sessionMod.createMotionSession(motion);
    const legacyFrame = sess.ingestRun({
      id: "run_legacy",
      status: "completed",
      reasoning_trace: [{ agent: "retrieval", action: "retrieval_completed" }],
    });
    assert.equal(legacyFrame.historyCoverage, "step_replay");
    assert.match(legacyFrame.events[0].event_id, /^legacy_evt_/);
  });

  it("Contract: normalizeHandoff reads snake_case & camelCase, respects explicit false, never fabricates sender/recipient", () => {
    const snakeFalse = motion.normalizeHandoff(
      { action: "peer_handoff_executed", sender: "reader", recipient: "retrieval", is_p2p: false, should_draw_arc: false, offer_id: "of1" },
      { allowNested: true }
    );
    assert.strictEqual(snakeFalse.isP2P, false);
    assert.strictEqual(snakeFalse.is_p2p, false);
    assert.strictEqual(snakeFalse.shouldDrawArc, false);
    assert.strictEqual(snakeFalse.should_draw_arc, false);
    assert.equal(snakeFalse.offerId, "of1");

    const missingParties = motion.normalizeHandoff(
      { action: "agent_handoff", status: "executed" },
      { allowNested: true }
    );
    assert.strictEqual(missingParties.sender, null, "Must NOT fabricate sender when missing");
    assert.strictEqual(missingParties.recipient, null, "Must NOT fabricate recipient when missing");
    assert.strictEqual(missingParties.shouldDrawArc, false);
  });

  it("Section 18 Crosswalk & A01–A04: projectFrameAt never leaks future verdicts/reports & separates citation from verification", () => {
    const sess = sessionMod.createMotionSession(motion);
    const run = fixtures.makeCrosswalkReferenceRun();
    sess.beginRun({ sessionId: "sess_r1", runId: run.id, documents: fixtures.DOCS_SAME_NAME, isPolling: false });
    sess.ingestRun(run, fixtures.SESSION_META_R1, { isViewingOnly: true });

    // Indices in makeCrosswalkReferenceRun:
    // 0: seq 10 (a1 start), 1: seq 10 (a2 start), 2: seq 11 (E1), 3: seq 12 (E2), 4: seq 13 (A4 verifies E1 only), 5: seq 14 (Writer cites E1 & E2), 6: seq 15 (run_completed)
    const atSeq12 = sess.getFrameAt(3);
    assert.equal(atSeq12.evidence.length, 2);
    assert.equal(atSeq12.kpi.verifiedCount, 0, "At seq 12 no verification mark may leak from seq 13");
    assert.equal(atSeq12.report.available, false, "Final report must not leak at seq 12");

    const atSeq13 = sess.getFrameAt(4);
    const e1At13 = atSeq13.evidence.find(e => e.evidence_id === "E1");
    const e2At13 = atSeq13.evidence.find(e => e.evidence_id === "E2");
    assert.equal(e1At13.verification_state, "verified");
    assert.equal(e2At13.verification_state, "retrieved");

    const atSeq14 = sess.getFrameAt(5);
    const e2At14 = atSeq14.evidence.find(e => e.evidence_id === "E2");
    assert.equal(e2At14.is_cited, true, "Writer cited E2");
    assert.equal(e2At14.verification_state, "retrieved", "Writer citing E2 must NOT turn E2 into verified");
    assert.equal(atSeq14.report.available, true);
  });
});
