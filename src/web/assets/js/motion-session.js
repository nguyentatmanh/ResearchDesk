/**
 * ResearchDesk — Shared Motion Session Store (PR 1, Section 05)
 *
 * Single source of truth for one research run across PDF, Orchestration Map,
 * Activity/Evidence Inspector, Inline Chat Card, and Playback Controller.
 *
 * Dual-mode: browser global (`window.ResearchDeskMotionSession`) + CommonJS (`module.exports`).
 */

(function (globalScope) {
  "use strict";

  const CANONICAL_ROLES = [
    "supervisor",
    "scout",
    "retrieval",
    "reader",
    "summarizer",
    "fact_checker",
    "writer",
  ];

  const ROLE_CODES = {
    supervisor: "Hub",
    scout: "A0",
    retrieval: "A1",
    reader: "A2",
    summarizer: "A3",
    fact_checker: "A4",
    writer: "A5",
  };

  function getMotionApi(injectedApi) {
    if (injectedApi && typeof injectedApi === "object") return injectedApi;
    if (globalScope && globalScope.ResearchDeskMotion) return globalScope.ResearchDeskMotion;
    if (typeof require === "function") {
      try {
        return require("./agent-motion.js");
      } catch (_) {}
    }
    return {};
  }

  function safeArray(v) {
    return Array.isArray(v) ? v : [];
  }

  function cloneRef(r) {
    return r && typeof r === "object" ? { ...r } : r;
  }

  function mergeEventRecord(prev, next) {
    if (!prev) return { ...next };
    // Monotonic acceptance protection: never let a stale copy erase an established boolean `accepted` decision
    let accepted = next.accepted;
    if (typeof prev.accepted === "boolean" && typeof next.accepted !== "boolean") {
      accepted = prev.accepted;
    } else if (prev.accepted === false && next.accepted !== true) {
      accepted = false;
    }

    // Preserve richer non-empty metadata without rolling back status/sequence
    const mergedRefs = safeArray(next.evidence_refs).length >= safeArray(prev.evidence_refs).length
      ? safeArray(next.evidence_refs)
      : safeArray(prev.evidence_refs);
    const mergedClaims = safeArray(next.claim_verifications).length >= safeArray(prev.claim_verifications).length
      ? safeArray(next.claim_verifications)
      : safeArray(prev.claim_verifications);
    const mergedPages = safeArray(next.pages).length >= safeArray(prev.pages).length
      ? safeArray(next.pages)
      : safeArray(prev.pages);
    const mergedDetail = next.detail && next.detail.length >= (prev.detail || "").length
      ? next.detail
      : (prev.detail || next.detail || "");

    const seq = Number.isInteger(prev.sequence) && Number.isInteger(next.sequence)
      ? Math.max(prev.sequence, next.sequence)
      : (Number.isInteger(next.sequence) ? next.sequence : prev.sequence);

    return {
      ...prev,
      ...next,
      sequence: seq,
      accepted,
      detail: mergedDetail,
      title: next.title || prev.title,
      evidence_refs: mergedRefs,
      has_direct_evidence: mergedRefs.length > 0,
      claim_verifications: mergedClaims,
      pages: mergedPages,
      next_role: next.next_role || prev.next_role || null,
      next_node: next.next_node || prev.next_node || null,
      next_active_roles: safeArray(next.next_active_roles).length > 0 ? safeArray(next.next_active_roles) : safeArray(prev.next_active_roles),
      executed_roles: safeArray(next.executed_roles).length > 0 ? safeArray(next.executed_roles) : safeArray(prev.executed_roles),
      parallel_task_count: next.parallel_task_count ?? prev.parallel_task_count ?? null,
      handoff: next.handoff || prev.handoff || null,
      stats: next.stats ? { ...(prev.stats || {}), ...next.stats } : (prev.stats || null),
      duration_ms: next.duration_ms ?? prev.duration_ms ?? null,
      finished_at: next.finished_at || prev.finished_at || null,
      started_at: prev.started_at || next.started_at || null,
    };
  }

  function mergeNormalizedEvents(existingMap, incomingEvents, runId = null) {
    const map = existingMap instanceof Map ? existingMap : new Map();
    const addedEventIds = [];
    const enrichedEventIds = [];
    const duplicateSequenceAnomalies = [];
    const seqToEventId = new Map();

    for (const ev of map.values()) {
      if (ev && Number.isInteger(ev.sequence) && ev.event_id) {
        seqToEventId.set(ev.sequence, String(ev.event_id));
      }
    }

    for (const ev of safeArray(incomingEvents)) {
      if (!ev || typeof ev !== "object") continue;
      if (runId && ev.run_id && String(ev.run_id) !== String(runId)) continue;
      const eid = String(ev.event_id || "").trim();
      if (!eid) continue;
      const key = runId ? `${runId}:${eid}` : eid;
      const prev = map.get(key);
      if (!prev) {
        if (Number.isInteger(ev.sequence)) {
          const existingAtSeq = seqToEventId.get(ev.sequence);
          if (existingAtSeq && existingAtSeq !== eid) {
            duplicateSequenceAnomalies.push({
              sequence: ev.sequence,
              existingEventId: existingAtSeq,
              incomingEventId: eid,
            });
          } else {
            seqToEventId.set(ev.sequence, eid);
          }
        }
        map.set(key, { ...ev, run_id: ev.run_id || runId || null });
        addedEventIds.push(eid);
      } else {
        const merged = mergeEventRecord(prev, ev);
        const enriched =
          merged.detail !== prev.detail ||
          safeArray(merged.evidence_refs).length !== safeArray(prev.evidence_refs).length ||
          safeArray(merged.claim_verifications).length !== safeArray(prev.claim_verifications).length ||
          merged.duration_ms !== prev.duration_ms ||
          merged.accepted !== prev.accepted;
        map.set(key, merged);
        if (enriched) enrichedEventIds.push(eid);
      }
    }

    const ordered = Array.from(map.values()).sort((a, b) => {
      const sa = Number.isFinite(Number(a.sequence)) ? Number(a.sequence) : 0;
      const sb = Number.isFinite(Number(b.sequence)) ? Number(b.sequence) : 0;
      if (sa !== sb) return sa - sb;
      return String(a.event_id || "").localeCompare(String(b.event_id || ""));
    });

    return {
      eventsByKey: map,
      orderedEvents: ordered,
      addedEventIds,
      enrichedEventIds,
      duplicateSequenceAnomalies,
      changed: addedEventIds.length > 0 || enrichedEventIds.length > 0,
    };
  }

  function detectSequenceGaps(orderedEvents, { lastSequence = null, expectStartAtOne = false } = {}) {
    const seqSet = new Set();
    let minSeq = Infinity;
    let maxSeq = 0;
    for (const ev of safeArray(orderedEvents)) {
      if (!ev || typeof ev !== "object") continue;
      const s = ev.sequence;
      if (Number.isInteger(s) && s >= 1) {
        seqSet.add(s);
        if (s < minSeq) minSeq = s;
        if (s > maxSeq) maxSeq = s;
      }
    }
    if (Number.isInteger(lastSequence) && lastSequence > maxSeq) {
      maxSeq = lastSequence;
    }
    if (seqSet.size === 0 || !Number.isFinite(minSeq)) {
      return {
        hasGap: false,
        hasPrefixEviction: false,
        missingSequences: [],
        minSequence: null,
        maxSequence: maxSeq || null,
      };
    }
    const startSeq = expectStartAtOne ? 1 : minSeq;
    const missing = [];
    for (let s = startSeq; s <= maxSeq; s++) {
      if (!seqSet.has(s)) {
        missing.push(s);
        if (missing.length >= 200) break;
      }
    }
    return {
      hasGap: missing.length > 0,
      hasPrefixEviction: minSeq > 1,
      missingSequences: missing,
      minSequence: minSeq,
      maxSequence: maxSeq,
    };
  }

  function buildEvidenceKey(api, ref) {
    const canonicalDoc = typeof api.canonicalMotionDocKey === "function"
      ? api.canonicalMotionDocKey({
          catalog_id: ref.catalog_id,
          document_id: ref.document_id,
          doc_name: ref.doc_name,
        })
      : String(ref.catalog_id || ref.document_id || ref.doc_name || "unknown").toLowerCase();
    const docPart = JSON.stringify([canonicalDoc || "unknown", ref.document_sha256 || null]);
    const pagePart = Number.isInteger(ref.page) ? ref.page : (parseInt(ref.page, 10) || 0);
    const idPart = String(ref.evidence_id || ref.source_unit_id || ref.chunk_id || "").trim();
    // Do not truncate a legacy quote: adjacent passages can have the same prefix.
    return JSON.stringify([docPart, pagePart, idPart, ref.occurrence_id || null,
      ref.figure_id || null, ref.occurrence_id ? null : [
        ref.bbox, ref.normalized_bbox, ref.visual_bbox, ref.pdfjs_region, ref.regions, ref.quote,
      ]]);
  }

  function computeConcurrencySummary(motionState, slicedEvents) {
    const running = safeArray(motionState?.runningTasks);
    const queued = safeArray(motionState?.queuedTasks);
    if (running.length > 0) {
      const roles = Array.from(new Set(running.map(t => t.role).filter(Boolean)));
      if (roles.length >= 2) {
        return {
          mode: "parallel_agents",
          activeAgentCount: roles.length,
          activeTaskCount: running.length,
          label: `${roles.length} Agent chạy song song`,
        };
      }
      if (roles.length === 1 && running.length >= 2) {
        return {
          mode: "multi_task_single_agent",
          activeAgentCount: 1,
          activeTaskCount: running.length,
          label: `1 Agent · ${running.length} tác vụ`,
        };
      }
      return {
        mode: "single_task",
        activeAgentCount: roles.length,
        activeTaskCount: running.length,
        label: `1 Agent · 1 tác vụ`,
      };
    }
    if (queued.length >= 2) {
      return {
        mode: "queued_batch",
        activeAgentCount: 0,
        activeTaskCount: 0,
        queuedTaskCount: queued.length,
        label: "Cùng đợt xử lý",
      };
    }
    const latest = safeArray(slicedEvents).slice(-1)[0] || null;
    if (latest && latest.event_type === "parallel_dispatch" && safeArray(latest.dispatched_tasks).length >= 2) {
      return {
        mode: "batch_dispatch",
        activeAgentCount: 0,
        activeTaskCount: 0,
        label: "Cùng đợt xử lý",
      };
    }
    if (latest && latest.accepted !== false) {
      const execRoles = safeArray(latest.executed_roles).filter(r => r && r !== "supervisor");
      const parCount = Number.isInteger(latest.parallel_task_count) ? latest.parallel_task_count : 0;
      if (execRoles.length >= 2) {
        return {
          mode: "parallel_agents",
          activeAgentCount: execRoles.length,
          activeTaskCount: Math.max(parCount, execRoles.length),
          roles: execRoles,
          label: `${execRoles.length} Agent chạy song song`,
        };
      }
      if (parCount >= 2) {
        const singleRole = execRoles[0] || (latest.role && latest.role !== "supervisor" ? latest.role : null);
        if (singleRole) {
          return {
            mode: "multi_task_single_agent",
            activeAgentCount: 1,
            activeTaskCount: parCount,
            roles: [singleRole],
            label: `1 Agent · ${parCount} tác vụ`,
          };
        }
      }
    }
    return {
      mode: "idle",
      activeAgentCount: 0,
      activeTaskCount: 0,
      label: "",
    };
  }

  function projectFrameAt(allOrderedEvents, stepIndex, options = {}) {
    const api = getMotionApi(options.api);
    const events = safeArray(allOrderedEvents);
    const totalCount = events.length;
    const isAtHead = totalCount === 0 || stepIndex === null || stepIndex === undefined || stepIndex >= totalCount - 1;
    const clampedIndex = totalCount === 0
      ? -1
      : Math.max(0, Math.min(totalCount - 1, isAtHead ? totalCount - 1 : Number(stepIndex)));
    const slicedEvents = clampedIndex >= 0 ? events.slice(0, clampedIndex + 1) : [];
    const currentEvent = clampedIndex >= 0 ? slicedEvents[clampedIndex] : null;

    // Crucial anti-leak invariant (PR 4 Section 10 / A07):
    // When projecting an earlier step, NEVER pass final liveProgress or final runStatus="completed"!
    const hasTerminalInSlice = slicedEvents.some(e =>
      e && (e.event_type === "run_completed" || e.event_type === "run_failed" || e.event_type === "run_cancelled")
    );
    const terminalInSlice = slicedEvents.slice().reverse().find(e =>
      e && (e.event_type === "run_completed" || e.event_type === "run_failed" || e.event_type === "run_cancelled")
    ) || null;
    const projectedStatus = isAtHead
      ? (options.awaitingFinalMotion ? "processing" : String(options.runStatus || (terminalInSlice ? terminalInSlice.status : "processing")).toLowerCase())
      : (terminalInSlice ? String(terminalInSlice.status || "completed").toLowerCase() : "processing");
    const effectiveLp = isAtHead ? (options.liveProgress || null) : null;

    const motionState = typeof api.reduceLiveMotionState === "function"
      ? api.reduceLiveMotionState(slicedEvents, effectiveLp, projectedStatus)
      : {
          timelineRows: [],
          runningTasks: [],
          queuedTasks: [],
          waitingRetryTasks: [],
          activeRoles: [],
          activeSource: "idle",
          completedRoles: [],
          acceptedEventIds: new Set(slicedEvents.filter(e => e.accepted !== false).map(e => String(e.event_id))),
          acceptedEvents: slicedEvents.filter(e => e.accepted !== false),
          rejectedDiagnostics: [],
          latestEvidenceEvent: null,
          latestAcceptedEvent: slicedEvents[slicedEvents.length - 1] || null,
          terminalEvent: terminalInSlice,
          isTerminal: hasTerminalInSlice,
        };

    const acceptedEvents = safeArray(motionState.acceptedEvents);
    const normRole = typeof api.normalizeRoleKey === "function"
      ? api.normalizeRoleKey
      : (r) => String(r || "").toLowerCase();

    // 1. Build 7-role state map strictly from events up to `clampedIndex`
    const roles = {};
    for (const r of CANONICAL_ROLES) {
      roles[r] = {
        role: r,
        code: ROLE_CODES[r],
        status: "idle",
        statusLabel: "Chờ",
        activitySource: "idle",
        activeTasks: [],
        queuedTasks: [],
        waitingRetryTasks: [],
        completedTaskCount: 0,
        evidenceCount: 0,
        roundIndex: 0,
        attempt: 0,
        latestEventId: null,
        latestEventType: null,
        latestDetail: "",
        latestInput: null,
        latestOutput: null,
        durationMs: null,
        lastSequence: null,
      };
    }

    const roundSet = new Set([0]);
    for (const ev of acceptedEvents) {
      const r = normRole(ev.role || ev.node) || "supervisor";
      const rInfo = roles[r] || roles.supervisor;
      const rIdx = Number.isInteger(ev.round_index) ? ev.round_index : 0;
      roundSet.add(rIdx);
      rInfo.roundIndex = Math.max(rInfo.roundIndex, rIdx);
      if (Number.isInteger(ev.attempt)) rInfo.attempt = ev.attempt;
      rInfo.latestEventId = ev.event_id;
      rInfo.latestEventType = ev.event_type;
      rInfo.latestDetail = ev.detail || ev.title || rInfo.latestDetail;
      rInfo.lastSequence = ev.sequence ?? rInfo.lastSequence;
      if (ev.duration_ms !== null && ev.duration_ms !== undefined) {
        rInfo.durationMs = ev.duration_ms;
      }
      if (ev.event_type === "task_created" || ev.event_type === "task_started" || ev.event_type === "task_retried") {
        rInfo.latestInput = ev.detail || ev.document_id || rInfo.latestInput;
      }
      const evActLow = String(ev.action || "").trim().toLowerCase();
      const evStLow = String(ev.status || "").trim().toLowerCase();
      const isSubstantiveCompletion =
        (ev.event_type === "task_completed" || ev.event_type === "node_completed" || ev.event_type === "claim_verified") &&
        evStLow === "completed" &&
        evActLow !== "bypass_discovery" &&
        evActLow !== "task_skipped" &&
        evActLow !== "supervisor_hub_dispatched" &&
        evActLow !== "supervisor_decision_evaluated" &&
        evActLow !== "task_proposal_evaluated" &&
        evActLow !== "workflow_plan_selected";
      if (isSubstantiveCompletion) {
        rInfo.completedTaskCount += 1;
        const refCount = safeArray(ev.evidence_refs).length;
        const claimCount = safeArray(ev.claim_verifications).length;
        if (refCount > 0) {
          rInfo.latestOutput = `${refCount} nguồn trích dẫn${ev.pages?.length ? ` (Tr.${ev.pages.join(", ")})` : ""}`;
        } else if (claimCount > 0) {
          rInfo.latestOutput = `${claimCount} nhận định kiểm chứng`;
        } else if (ev.detail) {
          rInfo.latestOutput = ev.detail;
        }
      }
    }

    // Apply authoritative live/projected task states onto the 7 roles
    for (const rt of safeArray(motionState.runningTasks)) {
      const rk = normRole(rt.role) || "supervisor";
      if (roles[rk]) roles[rk].activeTasks.push({ ...rt });
    }
    for (const qt of safeArray(motionState.queuedTasks)) {
      const rk = normRole(qt.role) || "supervisor";
      if (roles[rk]) roles[rk].queuedTasks.push({ ...qt });
    }
    for (const wt of safeArray(motionState.waitingRetryTasks)) {
      const rk = normRole(wt.role) || "supervisor";
      if (roles[rk]) roles[rk].waitingRetryTasks.push({ ...wt });
    }

    const completedSet = new Set(safeArray(motionState.completedRoles).map(r => normRole(r)).filter(Boolean));
    const skippedSet = new Set(safeArray(motionState.skippedRoles).map(r => normRole(r)).filter(Boolean));
    const activeSet = new Set(safeArray(motionState.activeRoles).map(r => normRole(r)).filter(Boolean));
    const activeSource = String(motionState.activeSource || "idle");

    for (const r of CANONICAL_ROLES) {
      const info = roles[r];
      if (info.activeTasks.length > 0) {
        info.status = "running";
        info.statusLabel = "Đang chạy";
        info.activitySource = "actual";
      } else if (info.waitingRetryTasks.length > 0) {
        info.status = "waiting_retry";
        info.statusLabel = "Chờ thử lại";
        info.activitySource = "waiting_retry";
      } else if (activeSet.has(r) && !motionState.isTerminal) {
        if (activeSource === "predicted") {
          info.status = "predicted";
          info.statusLabel = "Dự kiến";
          info.activitySource = "predicted";
        } else if (activeSource === "queued") {
          info.status = "queued";
          info.statusLabel = "Đã xếp hàng";
          info.activitySource = "queued";
        } else {
          info.status = "running";
          info.statusLabel = "Đang chạy";
          info.activitySource = "actual";
        }
      } else if (info.queuedTasks.length > 0 && !motionState.isTerminal) {
        info.status = "queued";
        info.statusLabel = "Đã xếp hàng";
        info.activitySource = "queued";
      } else if (completedSet.has(r)) {
        info.status = "completed";
        info.statusLabel = "Hoàn tất";
        info.activitySource = "actual";
      } else if (skippedSet.has(r)) {
        info.status = "skipped";
        info.statusLabel = "Bỏ qua";
        info.activitySource = "actual";
      } else {
        info.status = "idle";
        info.statusLabel = "Chờ";
        info.activitySource = "idle";
      }
    }

    // 2. Build evidence map + per-claim verification map strictly up to `clampedIndex`
    const evidenceByKey = new Map();
    const evidenceByIdIndex = new Map();
    const handoffsByKey = new Map();
    const claimVerificationsInSlice = [];
    let targetsTruncated = false;
    let claimVerificationsTruncated = false;

    for (const ev of acceptedEvents) {
      if (ev.targets_truncated) targetsTruncated = true;
      if (ev.claim_verifications_truncated) claimVerificationsTruncated = true;
      const evRole = normRole(ev.role || ev.node) || "supervisor";
      const evRound = Number.isInteger(ev.round_index) ? ev.round_index : 0;

      // Ingest evidence refs from this accepted event
      for (let refIdx = 0; refIdx < safeArray(ev.evidence_refs).length; refIdx++) {
        const rawRef = ev.evidence_refs[refIdx];
        if (!rawRef || typeof rawRef !== "object") continue;
        const ref = typeof api.normalizeEvidenceRef === "function"
          ? api.normalizeEvidenceRef(rawRef)
          : cloneRef(rawRef);
        if (!ref) continue;
        let key = buildEvidenceKey(api, ref);
        // Older Writer events omit the bbox. Only enrich a unique, compatible occurrence.
        if (!ref.occurrence_id && !ref.bbox && !ref.pdfjs_region && !ref.normalized_bbox && !ref.visual_bbox &&
            !ref.regions && !ref.figure_box && (ref.evidence_id || ref.source_unit_id) && api.rankEventEvidence) {
          const candidates = Array.from(evidenceByKey.values());
          const matches = api.rankEventEvidence({ evidence_refs: [ref] }, candidates);
          if (matches.size === 1) key = matches.keys().next().value.key;
        }
        const owner = typeof api.resolveTargetOwner === "function"
          ? api.resolveTargetOwner(ref, ev, { index: refIdx, runningTasks: motionState.runningTasks })
          : { role: ref.origin_role || ref.role || (evRole !== "supervisor" ? evRole : null), taskId: ref.origin_task_id || ev.task_id || null };

        const prev = evidenceByKey.get(key);
        const refIsCited = ref.is_cited === true;
        const nextEntry = prev
          ? {
              ...prev,
              quote: ref.quote && ref.quote.length >= (prev.quote || "").length ? ref.quote : prev.quote,
              bbox: ref.bbox || prev.bbox,
              normalized_bbox: ref.normalized_bbox || prev.normalized_bbox || null,
              visual_bbox: ref.visual_bbox || prev.visual_bbox || null,
              regions: ref.regions || prev.regions || null,
              pdfjs_region: ref.pdfjs_region || prev.pdfjs_region || null,
              figure_id: ref.figure_id || prev.figure_id || null,
              figure_box: ref.figure_box || prev.figure_box || null,
              region_verified: ref.region_verified === true || prev.region_verified === true,
              unit_type: ref.unit_type && ref.unit_type !== "text" ? ref.unit_type : (prev.unit_type || ref.unit_type || "text"),
              extraction_method: ref.extraction_method || prev.extraction_method || null,
              origin_role: prev.origin_role || owner.role || null,
              origin_task_id: prev.origin_task_id || owner.taskId || null,
              is_cited: prev.is_cited || refIsCited,
              last_sequence: ev.sequence ?? prev.last_sequence,
            }
          : {
              key,
              evidence_id: ref.evidence_id || null,
              source_unit_id: ref.source_unit_id || null,
              chunk_id: ref.chunk_id || null,
              document_id: ref.catalog_id || ref.document_id || null,
              catalog_id: ref.catalog_id || null,
              document_sha256: ref.document_sha256 || null,
              occurrence_id: ref.occurrence_id || null,
              region_verified: ref.region_verified === true,
              figure_box: ref.figure_box || null,
              doc_name: ref.doc_name || null,
              page: ref.page,
              quote: ref.quote || "",
              bbox: ref.bbox || null,
              normalized_bbox: ref.normalized_bbox || null,
              visual_bbox: ref.visual_bbox || null,
              regions: ref.regions || null,
              pdfjs_region: ref.pdfjs_region || null,
              figure_id: ref.figure_id || null,
              unit_type: ref.unit_type || "text",
              extraction_method: ref.extraction_method || null,
              role: ref.role || owner.role || null,
              origin_role: owner.role || null,
              origin_task_id: owner.taskId || null,
              is_cited: refIsCited,
              verification_state: "retrieved",
              verdict: null,
              rationale: null,
              claim_results: [],
              first_sequence: ev.sequence ?? null,
              last_sequence: ev.sequence ?? null,
              round_index: evRound,
              event_id: ev.event_id,
            };

        evidenceByKey.set(key, nextEntry);
        if (nextEntry.evidence_id) {
          const list = evidenceByIdIndex.get(nextEntry.evidence_id) || [];
          if (!list.includes(key)) list.push(key);
          evidenceByIdIndex.set(nextEntry.evidence_id, list);
        }
        if (nextEntry.source_unit_id) {
          const list = evidenceByIdIndex.get(nextEntry.source_unit_id) || [];
          if (!list.includes(key)) list.push(key);
          evidenceByIdIndex.set(nextEntry.source_unit_id, list);
        }
        if (!prev && nextEntry.origin_role && roles[nextEntry.origin_role]) {
          roles[nextEntry.origin_role].evidenceCount += 1;
        }
      }

      // Apply per-claim verification verdicts strictly from THIS event (PR 4 / R01 / A07!)
      // Writer NEVER self-verifies evidence!
      const isVerifyingEvent = evRole === "fact_checker" || ev.event_type === "claim_verified";
      if (isVerifyingEvent) {
        const cvs = safeArray(ev.claim_verifications);
        if (cvs.length > 0) {
          for (const cv of cvs) {
            if (!cv || typeof cv !== "object") continue;
            claimVerificationsInSlice.push({ ...cv, round_index: evRound, sequence: ev.sequence });
            const cid = String(cv.claim_id || cv.id || "").trim() || null;
            const ctext = String(cv.claim_text || cv.claim || "").trim();
            for (const er of safeArray(cv.evidence_results)) {
              if (!er || typeof er !== "object") continue;
              const rawV = String(er.verdict || cv.verdict || "").trim().toUpperCase();
              const normV = (rawV === "CONTRADICT" || rawV === "REJECT" || rawV === "REJECTED")
                ? "CONTRADICT"
                : ((rawV === "SUPPORT" || rawV === "SUPPORTED" || rawV === "VERIFIED") ? "SUPPORT" : "NOT_ENOUGH_INFO");
              const rationale = String(er.rationale || cv.rationale || "").trim();
              const matches = api.rankEventEvidence?.({ evidence_refs: [er] }, Array.from(evidenceByKey.values()));
              const matchedKeys = matches
                ? Array.from(matches.keys(), e => e.key)
                : evidenceByIdIndex.get(er.evidence_id || er.source_unit_id) || [];
              matchedKeys.forEach((mk) => {
                const entry = evidenceByKey.get(mk);
                if (!entry) return;
                entry.claim_results.push({
                  round_index: evRound,
                  claim_id: cid,
                  claim_text: ctext,
                  verdict: normV,
                  rationale,
                  sequence: ev.sequence ?? null,
                });
                // Recompute aggregate verdict for this evidence entry across its claims (CONTRADICT wins!)
                const verdicts = entry.claim_results.map(c => c.verdict);
                if (verdicts.includes("CONTRADICT")) {
                  entry.verdict = "CONTRADICT";
                  entry.verification_state = "rejected";
                } else if (verdicts.includes("SUPPORT")) {
                  entry.verdict = "SUPPORT";
                  entry.verification_state = "verified";
                } else {
                  entry.verdict = "NOT_ENOUGH_INFO";
                  entry.verification_state = "retrieved";
                }
                if (rationale) entry.rationale = rationale;
              });
            }
          }
        } else {
          // Fallback ONLY to explicit verified/rejected IDs on THIS event
          const rejIds = [...safeArray(ev.rejected_evidence_ids), ...safeArray(ev.rejected_unit_ids)].map(String);
          const verIds = [...safeArray(ev.verified_evidence_ids), ...safeArray(ev.verified_unit_ids)].map(String);
          for (const id of rejIds) {
            const keys = evidenceByIdIndex.get(id) || [];
            if (keys.length !== 1) continue;
            for (const mk of keys) {
              const entry = evidenceByKey.get(mk);
              if (entry) {
                entry.verdict = "CONTRADICT";
                entry.verification_state = "rejected";
              }
            }
          }
          for (const id of verIds) {
            const keys = evidenceByIdIndex.get(id) || [];
            if (keys.length !== 1) continue;
            for (const mk of keys) {
              const entry = evidenceByKey.get(mk);
              if (entry && entry.verdict !== "CONTRADICT") {
                entry.verdict = "SUPPORT";
                entry.verification_state = "verified";
              }
            }
          }
        }
      }

      // Collect & deduplicate handoffs via `normalizeHandoff` (A04!)
      const rawHandoff = ev.handoff && typeof ev.handoff === "object" ? ev.handoff : null;
      if (rawHandoff && typeof api.normalizeHandoff === "function") {
        const nh = api.normalizeHandoff(rawHandoff, {
          allowNested: true,
          runId: ev.run_id || options.runId || "",
          roundIndex: evRound,
        });
        if (nh) {
          const hKey = nh.dedupeKey;
          const prevH = handoffsByKey.get(hKey);
          const statusRank = { offered: 1, rejected: 2, escalated: 2, accepted: 3, executed: 4 };
          if (!prevH || (statusRank[nh.status] || 0) >= (statusRank[prevH.status] || 0)) {
            const labelMap = {
              offered: "Đã đề xuất",
              rejected: "Từ chối",
              escalated: "Chuyển cấp",
              accepted: "Đã nhận",
              executed: "Đã chuyển",
            };
            handoffsByKey.set(hKey, {
              ...nh,
              round_index: evRound,
              sequence: ev.sequence ?? null,
              event_id: ev.event_id,
              statusLabel: labelMap[nh.status] || nh.status,
              logOnly: nh.status === "offered" || nh.status === "rejected" || nh.status === "escalated",
              evidenceCount: safeArray(nh.evidenceRefs).length,
            });
          }
        }
      }
    }

    const evidenceList = Array.from(evidenceByKey.values());
    const handoffList = Array.from(handoffsByKey.values());
    const rounds = Array.from(roundSet).sort((a, b) => a - b);
    const currentRound = rounds[rounds.length - 1] || 0;
    const concurrency = computeConcurrencySummary(motionState, slicedEvents);

    const kpi = {
      stepIndex: clampedIndex,
      stepCount: totalCount,
      roundCount: rounds.length,
      currentRound,
      evidenceCount: evidenceList.length,
      verifiedCount: evidenceList.filter(e => e.verification_state === "verified").length,
      rejectedCount: evidenceList.filter(e => e.verification_state === "rejected").length,
      notEnoughInfoCount: evidenceList.filter(e => e.verdict === "NOT_ENOUGH_INFO").length,
      citedCount: evidenceList.filter(e => e.is_cited === true).length,
      handoffCount: handoffList.filter(h => h.shouldDrawArc).length,
      activeAgentCount: concurrency.activeAgentCount,
      runningTaskCount: safeArray(motionState.runningTasks).length,
      targetsTruncated,
      claimVerificationsTruncated,
    };

    const isStepReplay = options.historyCoverage === "step_replay";
    const gapInfo = isStepReplay
      ? { hasGap: false, hasPrefixEviction: false, missingSequences: [], minSequence: 1, maxSequence: events.length }
      : detectSequenceGaps(events, {
          lastSequence: options.lastSequence ?? null,
          expectStartAtOne: Boolean(options.expectStartAtOne),
        });

    const hasWriterOrTerminal = hasTerminalInSlice || acceptedEvents.some(e =>
      normRole(e.role) === "writer" && (e.status === "completed" || e.event_type === "node_completed")
    );
    const reportAvailable = Boolean(
      options.reportMeta &&
      (options.reportMeta.hasReport || options.reportMeta.answerStatus) &&
      (isAtHead ? (motionState.isTerminal || hasWriterOrTerminal) : hasWriterOrTerminal)
    );

    const frame = {
      sessionId: options.sessionId || null,
      runId: options.runId || null,
      epoch: Number.isInteger(options.epoch) ? options.epoch : 0,
      status: projectedStatus,
      isTerminal: Boolean(motionState.isTerminal),
      isLive: !motionState.isTerminal && Boolean(options.isLiveRun),
      awaitingFinalMotion: Boolean(isAtHead && options.awaitingFinalMotion),
      timelineIncomplete: Boolean(isAtHead && options.timelineIncomplete),
      events: slicedEvents,
      allEventCount: totalCount,
      acceptedEvents,
      timelineRows: safeArray(motionState.timelineRows),
      rejectedDiagnostics: safeArray(motionState.rejectedDiagnostics),
      roles,
      roleOrder: CANONICAL_ROLES.slice(),
      runningTasks: safeArray(motionState.runningTasks),
      queuedTasks: safeArray(motionState.queuedTasks),
      waitingRetryTasks: safeArray(motionState.waitingRetryTasks),
      activeRoles: safeArray(motionState.activeRoles),
      activeSource,
      completedRoles: safeArray(motionState.completedRoles),
      concurrency,
      evidence: evidenceList,
      claimVerifications: claimVerificationsInSlice,
      handoffs: handoffList,
      rounds,
      currentRound,
      lastSequence: options.lastSequence ?? (events.length ? events[events.length - 1].sequence : 0),
      hasHistoryGap: gapInfo.hasGap,
      hasPrefixEviction: Boolean(gapInfo.hasPrefixEviction),
      missingSequences: gapInfo.missingSequences,
      historyCoverage: options.historyCoverage || (gapInfo.hasGap ? "live_partial" : "live_complete"),
      latestEvidenceEvent: motionState.latestEvidenceEvent || null,
      latestAcceptedEvent: motionState.latestAcceptedEvent || null,
      latestLocationSequence: options.latestLocationSequence ?? null,
      terminalEvent: motionState.terminalEvent || null,
      currentEvent,
      motionState,
      stepIndex: clampedIndex,
      stepCount: totalCount,
      liveHead: Math.max(-1, totalCount - 1),
      playhead: clampedIndex,
      isFollowingLive: Boolean(options.isFollowingLive ?? isAtHead),
      kpi,
      documents: safeArray(options.documents),
      question: String(options.question || ""),
      selection: options.selection ? { ...options.selection } : { role: null, filterRole: null, evidenceKey: null },
      canSeekReport: Boolean(options.reportMeta?.hasReport && !options.isLiveRun),
      report: reportAvailable ? { ...options.reportMeta, available: true } : { available: false, text: "", answerStatus: null, verificationStatus: null, warnings: [] },
      duplicateSequenceAnomalies: safeArray(options.duplicateSequenceAnomalies),
    };

    return Object.freeze(frame);
  }

  function createMotionSession(injectedApi = null) {
    const api = getMotionApi(injectedApi);
    const state = {
      sessionId: null,
      pollingRunId: null,
      viewingRunId: null,
      epoch: 0,
      disposed: false,
      runs: new Map(), // runId -> per-run compact store (NO canvas, NO PDFDocument!)
      listeners: new Set(),
      selection: {
        role: null,
        filterRole: null,
        evidenceKey: null,
      },
      playheadByRunId: new Map(),
      followLiveByRunId: new Map(),
      effectLedger: new Map(), // `${surface}:${cycleId}` -> Set<effectKey>
      effectCycleBySurface: new Map(),
      lastFrame: null,
    };

    function ensureRunBucket(runId) {
      const id = String(runId || "");
      let bucket = state.runs.get(id);
      if (!bucket) {
        bucket = {
          runId: id,
          sessionId: state.sessionId,
          question: "",
          status: "processing",
          documents: [],
          eventsByKey: new Map(),
          orderedEvents: [],
          lastSequence: 0,
          latestLocationSequence: null,
          liveProgress: null,
          liveProgressSequence: -1,
          awaitingFinalMotion: false,
          timelineIncomplete: false,
          historyCoverage: "live_complete",
          persistedCompleteThrough: null,
          duplicateSequenceAnomalies: [],
          reportMeta: {
            hasReport: false,
            text: "",
            answerStatus: null,
            verificationStatus: null,
            warnings: [],
          },
          isLiveRun: false,
        };
        state.runs.set(id, bucket);
      }
      return bucket;
    }

    function computeFrameForRun(runId) {
      if (!runId || !state.runs.has(String(runId))) return null;
      const b = state.runs.get(String(runId));
      const followLive = state.followLiveByRunId.has(b.runId) ? state.followLiveByRunId.get(b.runId) : true;
      const playhead = followLive
        ? Math.max(-1, b.orderedEvents.length - 1)
        : Math.max(-1, Math.min(b.orderedEvents.length - 1, state.playheadByRunId.get(b.runId) ?? (b.orderedEvents.length - 1)));

      return projectFrameAt(b.orderedEvents, playhead, {
        api,
        sessionId: b.sessionId || state.sessionId,
        runId: b.runId,
        epoch: state.epoch,
        runStatus: b.status,
        liveProgress: b.liveProgress,
        isLiveRun: b.isLiveRun,
        awaitingFinalMotion: b.awaitingFinalMotion,
        timelineIncomplete: b.timelineIncomplete,
        lastSequence: b.lastSequence,
        expectStartAtOne: b.persistedCompleteThrough !== null,
        historyCoverage: b.historyCoverage,
        latestLocationSequence: b.latestLocationSequence,
        documents: b.documents,
        question: b.question,
        selection: state.selection,
        isFollowingLive: followLive,
        reportMeta: b.reportMeta,
        duplicateSequenceAnomalies: b.duplicateSequenceAnomalies,
      });
    }

    function notify(frame) {
      state.lastFrame = frame;
      if (!frame || state.disposed) return;
      for (const listener of Array.from(state.listeners)) {
        try {
          listener(frame);
        } catch (err) {
          console.warn("MotionSession subscriber error:", err);
        }
      }
    }

    function beginRun({ sessionId = null, runId = null, question = "", documents = [], isPolling = true } = {}) {
      const nextRunId = runId ? String(runId) : null;
      const runChanged = nextRunId !== state.viewingRunId || (isPolling && nextRunId !== state.pollingRunId);
      if (runChanged) {
        state.epoch += 1;
      }
      if (sessionId !== null && sessionId !== undefined) {
        state.sessionId = String(sessionId);
      }
      if (isPolling) {
        state.pollingRunId = nextRunId;
      }
      state.viewingRunId = nextRunId;

      if (nextRunId) {
        const b = ensureRunBucket(nextRunId);
        if (sessionId) b.sessionId = String(sessionId);
        if (question) b.question = String(question);
        if (Array.isArray(documents) && documents.length > 0) {
          b.documents = documents.map(d => ({
            id: d?.id || d?.document_id || null,
            document_sha256: d?.document_sha256 || d?.sha256 || null,
            name: d?.name || d?.title || d?.id || "",
            title: d?.title || d?.name || d?.id || "",
          }));
        }
        b.isLiveRun = isPolling;
        state.followLiveByRunId.set(nextRunId, true);
        const frame = computeFrameForRun(nextRunId);
        notify(frame);
        return { epoch: state.epoch, frame };
      }
      state.lastFrame = null;
      return { epoch: state.epoch, frame: null };
    }

    function setViewingRun(runId, runData = null, sessionMeta = {}) {
      const nextId = runId ? String(runId) : null;
      state.viewingRunId = nextId;
      if (nextId && runData && typeof runData === "object") {
        return ingestRun(runData, sessionMeta, { isViewingOnly: true });
      }
      const frame = computeFrameForRun(nextId);
      notify(frame);
      return frame;
    }

    function ingestRun(data, meta = {}, opts = {}) {
      if (state.disposed || !data || typeof data !== "object") return state.lastFrame;
      const incomingRunId = String(data.id || data.run_id || "").trim();
      if (!incomingRunId) return state.lastFrame;

      // Epoch & active-run guard against late/stale responses!
      if (opts.epoch !== undefined && opts.epoch !== null && Number(opts.epoch) !== state.epoch) {
        return state.lastFrame;
      }
      if (opts.expectedRunId && String(opts.expectedRunId) !== incomingRunId) {
        return state.lastFrame;
      }

      const b = ensureRunBucket(incomingRunId);
      if (data.session_id) b.sessionId = String(data.session_id);
      if (data.question || data.query || data.request?.question) {
        b.question = String(data.question || data.query || data.request?.question || "");
      }
      if (Array.isArray(meta?.documents) && meta.documents.length > 0) {
        b.documents = meta.documents.map(d => ({
          id: d?.id || d?.document_id || null,
          document_sha256: d?.document_sha256 || d?.sha256 || null,
          name: d?.name || d?.title || d?.id || "",
          title: d?.title || d?.name || d?.id || "",
        }));
      } else if (Array.isArray(data.live_progress?.documents) && data.live_progress.documents.length > 0 && b.documents.length === 0) {
        b.documents = data.live_progress.documents.map(d => ({
          id: d?.id || null,
          document_sha256: d?.document_sha256 || d?.sha256 || null,
          name: d?.name || d?.id || "",
          title: d?.name || d?.id || "",
        }));
      }

      // Normalize ONCE per update using agent-motion.js canonical normalizer!
      const normalized = typeof api.normalizeMotionEvents === "function"
        ? api.normalizeMotionEvents(data, meta)
        : [];
      const merged = mergeNormalizedEvents(b.eventsByKey, normalized, incomingRunId);
      b.eventsByKey = merged.eventsByKey;
      b.orderedEvents = merged.orderedEvents;
      if (merged.duplicateSequenceAnomalies.length > 0) {
        b.duplicateSequenceAnomalies = [...b.duplicateSequenceAnomalies, ...merged.duplicateSequenceAnomalies].slice(-50);
      }

      // Monotonic sequence & live_progress snapshot update (stale poll with last_sequence=9 MUST NOT roll back seq 11!)
      const lp = data.live_progress && typeof data.live_progress === "object" ? data.live_progress : null;
      const incomingLastSeq = Number.isInteger(lp?.last_sequence)
        ? lp.last_sequence
        : (normalized.length > 0 ? Number(normalized[normalized.length - 1].sequence || 0) : 0);
      const isStaleLiveProgress = lp && b.liveProgressSequence >= 0 && incomingLastSeq > 0 && incomingLastSeq < b.liveProgressSequence;

      if (!isStaleLiveProgress && lp) {
        b.liveProgress = {
          ...lp,
          // Do not retain bulky duplicated arrays redundantly beyond what reducer needs
          motion_events: undefined,
          events: undefined,
        };
        if (incomingLastSeq > b.liveProgressSequence) {
          b.liveProgressSequence = incomingLastSeq;
        }
      }

      const maxEventSeq = b.orderedEvents.length > 0
        ? Number(b.orderedEvents[b.orderedEvents.length - 1].sequence || 0)
        : 0;
      b.lastSequence = Math.max(b.lastSequence, incomingLastSeq, maxEventSeq);

      const incomingLocSeq = lp?.latest_accepted_location_sequence;
      if (Number.isInteger(incomingLocSeq)) {
        b.latestLocationSequence = b.latestLocationSequence === null
          ? incomingLocSeq
          : Math.max(b.latestLocationSequence, incomingLocSeq);
      }

      // Track monotonic run status (never roll back terminal to processing on stale poll)
      const rawStatus = String(data.status || lp?.status || b.status || "processing").toLowerCase();
      const prevWasTerminal = b.status === "completed" || b.status === "failed" || b.status === "cancelled";
      if (!prevWasTerminal || rawStatus === "completed" || rawStatus === "failed" || rawStatus === "cancelled") {
        b.status = rawStatus;
      }
      b.awaitingFinalMotion = Boolean(opts.awaitingFinalMotion);
      b.timelineIncomplete = Boolean(opts.timelineIncomplete);
      b.isLiveRun = !opts.isViewingOnly && (b.status === "processing" || b.status === "queued" || b.status === "pending" || b.awaitingFinalMotion);

      // History coverage classification (Section 11)
      const hasLiveStream = Boolean(lp && (Array.isArray(lp.motion_events) || Array.isArray(lp.events))) || Array.isArray(data.motion_events);
      const hasTraceOnly = !hasLiveStream && Array.isArray(data.reasoning_trace) && data.reasoning_trace.length > 0;
      if (b.persistedCompleteThrough !== null && b.persistedCompleteThrough >= b.lastSequence) {
        b.historyCoverage = "full_persisted";
      } else if (hasTraceOnly) {
        b.historyCoverage = "step_replay";
      } else {
        const gaps = detectSequenceGaps(b.orderedEvents, { lastSequence: b.lastSequence, expectStartAtOne: false });
        b.historyCoverage = gaps.hasGap ? "live_partial" : "live_complete";
      }

      // Report metadata (kept separate from early step projections!)
      const rawReport = String(data.report || data.final_report || data.result?.report || "").trim();
      const warnings = [];
      if (data.error) warnings.push(String(data.error));
      if (data.warning) warnings.push(String(data.warning));
      if (Array.isArray(data.warnings)) warnings.push(...data.warnings.map(String));
      b.reportMeta = {
        hasReport: rawReport.length > 0,
        text: rawReport,
        citations: data.result?.citation_references || data.citation_references,
        evidence: data.result?.evidence || data.evidence || data.evidence_spans,
        figures: data.result?.figures || data.figures,
        trace: (data.reasoning_trace || []).filter(ev => ev?.action === "citation_audit"),
        answerStatus: data.answer_status || data.result?.answer_status || null,
        verificationStatus: data.verification_status || data.result?.verification_status || null,
        warnings,
      };

      if (!state.viewingRunId) {
        state.viewingRunId = incomingRunId;
      }

      const frame = computeFrameForRun(incomingRunId);
      if (incomingRunId === state.viewingRunId) {
        notify(frame);
      }
      return frame;
    }

    function ingestPersistedEvents(runId, rawEvents = [], { completeThrough = null, hasMore = false } = {}) {
      if (state.disposed || !runId) return state.lastFrame;
      const b = ensureRunBucket(runId);
      const normalized = typeof api.normalizeMotionEvents === "function"
        ? api.normalizeMotionEvents({ id: runId, status: b.status, motion_events: rawEvents }, { documents: b.documents })
        : [];
      // When replacing synthetic trace-only placeholder steps (`step_replay`) with real persisted motion events,
      // drop the synthetic placeholders so persisted events with full evidence_refs & claim_verifications take over cleanly.
      const baseMap = (normalized.length > 0 && b.historyCoverage === "step_replay")
        ? new Map()
        : b.eventsByKey;
      const merged = mergeNormalizedEvents(baseMap, normalized, runId);
      b.eventsByKey = merged.eventsByKey;
      b.orderedEvents = merged.orderedEvents;
      const maxEventSeq = b.orderedEvents.length > 0
        ? Number(b.orderedEvents[b.orderedEvents.length - 1].sequence || 0)
        : 0;
      b.lastSequence = Math.max(b.historyCoverage === "step_replay" ? 0 : b.lastSequence, maxEventSeq);
      if (Number.isInteger(completeThrough)) {
        b.persistedCompleteThrough = completeThrough;
      }
      const gaps = detectSequenceGaps(b.orderedEvents, { lastSequence: b.lastSequence, expectStartAtOne: true });
      b.historyCoverage = (!hasMore && !gaps.hasGap && Number.isInteger(b.persistedCompleteThrough) && b.persistedCompleteThrough >= b.lastSequence)
        ? "full_persisted"
        : (gaps.hasGap ? "live_partial" : "live_complete");

      if (state.followLiveByRunId.get(String(runId)) !== false) {
        state.playheadByRunId.set(String(runId), Math.max(-1, b.orderedEvents.length - 1));
      }

      const frame = computeFrameForRun(runId);
      if (String(runId) === state.viewingRunId) {
        notify(frame);
      }
      return frame;
    }

    function setPlayhead(index, { followLive = false } = {}) {
      if (!state.viewingRunId || !state.runs.has(state.viewingRunId)) return null;
      const b = state.runs.get(state.viewingRunId);
      const maxIdx = Math.max(-1, b.orderedEvents.length - 1);
      const clamped = maxIdx < 0 ? -1 : Math.max(0, Math.min(maxIdx, Number(index) || 0));
      state.followLiveByRunId.set(state.viewingRunId, Boolean(followLive));
      state.playheadByRunId.set(state.viewingRunId, followLive ? maxIdx : clamped);
      const frame = computeFrameForRun(state.viewingRunId);
      notify(frame);
      return frame;
    }

    function goLive() {
      if (!state.viewingRunId || !state.runs.has(state.viewingRunId)) return null;
      const b = state.runs.get(state.viewingRunId);
      return setPlayhead(Math.max(0, b.orderedEvents.length - 1), { followLive: true });
    }

    function setSelection(patch = {}) {
      state.selection = { ...state.selection, ...(patch || {}) };
      const frame = computeFrameForRun(state.viewingRunId);
      notify(frame);
      return frame;
    }

    function subscribe(listener) {
      if (typeof listener !== "function") return () => {};
      state.listeners.add(listener);
      return () => {
        state.listeners.delete(listener);
      };
    }

    function getFrame() {
      return state.lastFrame || computeFrameForRun(state.viewingRunId);
    }

    function getFrameAt(index, runId = null) {
      const id = String(runId || state.viewingRunId || "");
      const b = state.runs.get(id);
      if (!b) return null;
      return projectFrameAt(b.orderedEvents, index, {
        api,
        sessionId: b.sessionId || state.sessionId,
        runId: b.runId,
        epoch: state.epoch,
        runStatus: b.status,
        liveProgress: b.liveProgress,
        isLiveRun: b.isLiveRun,
        awaitingFinalMotion: b.awaitingFinalMotion,
        timelineIncomplete: b.timelineIncomplete,
        lastSequence: b.lastSequence,
        historyCoverage: b.historyCoverage,
        latestLocationSequence: b.latestLocationSequence,
        documents: b.documents,
        question: b.question,
        selection: state.selection,
        isFollowingLive: false,
        reportMeta: b.reportMeta,
      });
    }

    function hasEffectPlayed(surface, key) {
      const cycle = state.effectCycleBySurface.get(surface) || 0;
      const bucket = state.effectLedger.get(`${surface}:${cycle}`);
      return Boolean(bucket && bucket.has(String(key)));
    }

    function markEffectPlayed(surface, key) {
      const cycle = state.effectCycleBySurface.get(surface) || 0;
      const lk = `${surface}:${cycle}`;
      let bucket = state.effectLedger.get(lk);
      if (!bucket) {
        bucket = new Set();
        state.effectLedger.set(lk, bucket);
      }
      const k = String(key);
      if (bucket.has(k)) return false;
      bucket.add(k);
      return true;
    }

    function resetEffects(surface = null) {
      if (surface) {
        const nextCycle = (state.effectCycleBySurface.get(surface) || 0) + 1;
        state.effectCycleBySurface.set(surface, nextCycle);
        // Prune older ledger entries for this surface
        for (const k of Array.from(state.effectLedger.keys())) {
          if (k.startsWith(`${surface}:`) && k !== `${surface}:${nextCycle}`) {
            state.effectLedger.delete(k);
          }
        }
      } else {
        state.effectLedger.clear();
        state.effectCycleBySurface.clear();
      }
    }

    function getDebugSummary() {
      const f = getFrame();
      if (!f) return { epoch: state.epoch, runId: null, eventCount: 0 };
      return {
        epoch: state.epoch,
        sessionId: f.sessionId,
        runId: f.runId,
        pollingRunId: state.pollingRunId,
        viewingRunId: state.viewingRunId,
        status: f.status,
        isTerminal: f.isTerminal,
        eventCount: f.allEventCount,
        acceptedCount: f.acceptedEvents.length,
        rejectedCount: f.rejectedDiagnostics.length,
        evidenceCount: f.evidence.length,
        handoffCount: f.handoffs.length,
        lastSequence: f.lastSequence,
        hasHistoryGap: f.hasHistoryGap,
        missingSequences: f.missingSequences.slice(0, 10),
        historyCoverage: f.historyCoverage,
        activeRoles: f.activeRoles.slice(),
        activeSource: f.activeSource,
        playhead: f.playhead,
        liveHead: f.liveHead,
        isFollowingLive: f.isFollowingLive,
      };
    }

    function dispose() {
      state.disposed = true;
      state.listeners.clear();
      state.runs.clear();
      state.playheadByRunId.clear();
      state.followLiveByRunId.clear();
      state.effectLedger.clear();
      state.effectCycleBySurface.clear();
      state.lastFrame = null;
    }

    return {
      beginRun,
      setViewingRun,
      ingestRun,
      ingestPersistedEvents,
      setPlayhead,
      goLive,
      setSelection,
      subscribe,
      getFrame,
      getFrameAt,
      getEpoch: () => state.epoch,
      getPollingRunId: () => state.pollingRunId,
      getViewingRunId: () => state.viewingRunId,
      hasEffectPlayed,
      markEffectPlayed,
      resetEffects,
      getDebugSummary,
      dispose,
    };
  }

  const exportsObj = {
    CANONICAL_ROLES,
    ROLE_CODES,
    createMotionSession,
    mergeNormalizedEvents,
    detectSequenceGaps,
    projectFrameAt,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportsObj;
  }
  if (globalScope) {
    globalScope.ResearchDeskMotionSession = exportsObj;
  }
})(typeof window !== "undefined" ? window : globalThis);
