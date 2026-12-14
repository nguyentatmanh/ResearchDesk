/**
 * ResearchDesk — Unified Motion Playback Controller (PR 2 & PR 4, Section 10)
 *
 * Single clock managing `liveHead` and `playhead`, `seek`, `step`, `pause`,
 * `resume`, `goLive`, `setSpeed`, `projectAt(index)`, and `buildTraceDrivenPhases`.
 *
 * Dual-mode: browser global (`window.ResearchDeskMotionPlayback`) + CommonJS (`module.exports`).
 */

(function (globalScope) {
  "use strict";

  const BASE_STEP_INTERVAL_MS = 1650;
  const ALLOWED_SPEEDS = [0.5, 1, 1.5, 2];

  function getSessionMod() {
    if (globalScope && globalScope.ResearchDeskMotionSession) return globalScope.ResearchDeskMotionSession;
    if (typeof require === "function") {
      try { return require("./motion-session.js"); } catch (_) {}
    }
    return null;
  }

  function getMotionApi() {
    if (globalScope && globalScope.ResearchDeskMotion) return globalScope.ResearchDeskMotion;
    if (typeof require === "function") {
      try { return require("./agent-motion.js"); } catch (_) {}
    }
    return null;
  }

  function normalizeSpeed(raw) {
    const num = Number(raw);
    if (!Number.isFinite(num) || num <= 0) return 1;
    let best = 1;
    let bestDiff = Infinity;
    for (const s of ALLOWED_SPEEDS) {
      const d = Math.abs(s - num);
      if (d < bestDiff) {
        bestDiff = d;
        best = s;
      }
    }
    return best;
  }

  function parseReliableEpochMs(ev) {
    if (!ev || typeof ev !== "object") return null;
    if (typeof ev.finished_at === "string" && ev.finished_at) {
      const t = Date.parse(ev.finished_at);
      if (Number.isFinite(t)) return t;
    }
    if (typeof ev.started_at === "string" && ev.started_at) {
      const t = Date.parse(ev.started_at);
      if (Number.isFinite(t)) return t;
    }
    if (Number.isFinite(Number(ev.timestamp)) && Number(ev.timestamp) > 1_000_000_000) {
      return Number(ev.timestamp) * 1000;
    }
    return null;
  }

  /**
   * Formats clock label without summing parallel task durations or inventing fake seconds!
   * Falls back to "Bước i/n" whenever reliable monotonic wall-clock timestamps are unavailable.
   */
  function formatPlaybackClock(events, playheadIndex) {
    const list = Array.isArray(events) ? events : [];
    const total = list.length;
    if (total === 0) return "Chưa có bước";
    const idx = Math.max(0, Math.min(total - 1, Number(playheadIndex) || 0));
    const stepText = `Bước ${idx + 1}/${total}`;

    const t0 = parseReliableEpochMs(list[0]);
    const tCur = parseReliableEpochMs(list[idx]);
    const tEnd = parseReliableEpochMs(list[total - 1]);
    if (t0 !== null && tCur !== null && tEnd !== null && tEnd > t0 && tCur >= t0) {
      const curSec = Math.max(0, (tCur - t0) / 1000);
      const totalSec = Math.max(curSec, (tEnd - t0) / 1000);
      return `${stepText} · ${curSec.toFixed(1)}s / ${totalSec.toFixed(1)}s`;
    }
    return stepText;
  }

  /**
   * Pure trace-driven phase builder (extracted from Theatre choreography, Section 10).
   * Uses live sequence when full live events exist, snapshot events for history, or
   * falls back to `compileRunToStoryboard` when only raw trace exists.
   */
  function buildTraceDrivenPhases(runData, sessionMeta = {}, injectedApi = null) {
    const api = injectedApi || getMotionApi();
    if (!runData || typeof runData !== "object") {
      return { source: "empty", phases: [], steps: [] };
    }
    const normalized = api && typeof api.normalizeMotionEvents === "function"
      ? api.normalizeMotionEvents(runData, sessionMeta)
      : [];
    const hasLiveSeq = Array.isArray(runData.motion_events) && runData.motion_events.length > 0
      || (Array.isArray(runData.live_progress?.motion_events) && runData.live_progress.motion_events.length > 0);
    const hasTraceSnapshots = !hasLiveSeq && normalized.some(e => e && e.from_trace_snapshot);

    if (normalized.length > 0 && (hasLiveSeq || hasTraceSnapshots)) {
      const phases = normalized
        .filter(e => e && e.accepted !== false)
        .map((ev, idx) => ({
          index: idx,
          event_id: ev.event_id,
          sequence: ev.sequence,
          role: ev.role,
          event_type: ev.event_type,
          status: ev.status,
          round_index: ev.round_index || 0,
          attempt: ev.attempt ?? 0,
          targets: Array.isArray(ev.evidence_refs) ? ev.evidence_refs : [],
          location_ref: ev.location_ref || null,
          claim_verifications: Array.isArray(ev.claim_verifications) ? ev.claim_verifications : [],
          handoff: ev.handoff || null,
          duration_ms: ev.duration_ms ?? null,
          started_at: ev.started_at || null,
          finished_at: ev.finished_at || null,
          title: ev.title || ev.detail || ev.event_type,
        }));
      return {
        source: hasLiveSeq ? "live_sequence" : "trace_snapshots",
        phases,
        steps: phases,
      };
    }

    const sb = api && typeof api.compileRunToStoryboard === "function"
      ? api.compileRunToStoryboard(runData, sessionMeta)
      : { steps: [] };
    const sbSteps = Array.isArray(sb?.steps) ? sb.steps : [];
    return {
      source: "storyboard_fallback",
      phases: sbSteps.map((s, idx) => ({
        index: idx,
        event_id: s.id || `sb_${idx}`,
        sequence: idx + 1,
        role: s.agentKey || "supervisor",
        event_type: s.action || "node_completed",
        status: "completed",
        round_index: Math.max(0, (s.roundIndex || 1) - 1),
        attempt: 1,
        targets: s.evidence ? [s.evidence] : [],
        location_ref: s.pdfPage ? { page: s.pdfPage, document_id: s.docId || null } : null,
        claim_verifications: [],
        handoff: s.handoff || null,
        duration_ms: s.durationSec ? Math.round(s.durationSec * 1000) : null,
        title: s.title || s.action || "",
      })),
      steps: sbSteps,
    };
  }

  function projectAt(events, index, options = {}) {
    const sessMod = getSessionMod();
    if (!sessMod || typeof sessMod.projectFrameAt !== "function") return null;
    return sessMod.projectFrameAt(events, index, options);
  }

  function createPlaybackController(options = {}) {
    const session = options.session || null;
    const onProjectFrame = typeof options.onProjectFrame === "function" ? options.onProjectFrame : () => {};
    const onCancelEffects = typeof options.onCancelEffects === "function" ? options.onCancelEffects : () => {};
    const isBusy = typeof options.isBusy === "function" ? options.isBusy : () => false;
    const scheduleTimer = typeof options.setTimeoutFn === "function" ? options.setTimeoutFn : setTimeout;
    const cancelTimer = typeof options.clearTimeoutFn === "function" ? options.clearTimeoutFn : clearTimeout;

    const state = {
      isPlaying: false,
      isPaused: false,
      isFollowingLive: true,
      speed: 1,
      playhead: -1,
      liveHead: -1,
      scrubGeneration: 0,
      timerId: null,
      disposed: false,
      listeners: new Set(),
      unsubscribeSession: null,
      lastRunId: null,
      lastEvents: [],
    };

    function clearTickTimer() {
      if (state.timerId !== null) {
        try { cancelTimer(state.timerId); } catch (_) {}
        state.timerId = null;
      }
    }

    function getState() {
      return {
        isPlaying: state.isPlaying,
        isPaused: state.isPaused,
        isFollowingLive: state.isFollowingLive,
        speed: state.speed,
        playhead: state.playhead,
        liveHead: state.liveHead,
        scrubGeneration: state.scrubGeneration,
        clockLabel: formatPlaybackClock(state.lastEvents, state.playhead),
      };
    }

    function notify() {
      if (state.disposed) return;
      const snap = getState();
      for (const fn of Array.from(state.listeners)) {
        try { fn(snap); } catch (_) {}
      }
    }

    function cancelPendingVisuals(reason = "seek") {
      state.scrubGeneration += 1;
      clearTickTimer();
      try {
        onCancelEffects({ reason, scrubGeneration: state.scrubGeneration });
      } catch (_) {}
    }

    function syncFromSessionFrame(frame) {
      if (!frame || state.disposed) return;
      const total = Math.max(0, Number(frame.allEventCount ?? frame.stepCount ?? 0));
      state.liveHead = Math.max(-1, total - 1);
      const nextRunId = frame.runId ? String(frame.runId) : null;
      const runChanged = nextRunId !== state.lastRunId;
      if (runChanged) {
        clearTickTimer();
        state.lastRunId = nextRunId;
        state.isPlaying = false;
        state.isPaused = false;
        state.isFollowingLive = Boolean(frame.isFollowingLive ?? true);
        state.lastEvents = Array.isArray(frame.events) ? frame.events : [];
        state.playhead = Number.isInteger(frame.playhead) ? frame.playhead : state.liveHead;
        notify();
        return;
      }
      // Keep full event timestamps reference from session bucket when available
      if (Array.isArray(frame.events) && frame.events.length >= state.lastEvents.length) {
        state.lastEvents = frame.events;
      } else if (total > 0 && frame.isFollowingLive && Array.isArray(frame.events)) {
        state.lastEvents = frame.events;
      }
      if (state.isFollowingLive && !state.isPaused) {
        state.playhead = state.liveHead;
      } else if (Number.isInteger(frame.playhead) && frame.playhead !== state.playhead && !state.isPlaying) {
        if (frame.isFollowingLive) {
          state.isPaused = false;
          state.isFollowingLive = true;
          state.playhead = frame.playhead;
        } else {
          state.playhead = Math.max(-1, Math.min(state.liveHead, frame.playhead));
        }
      } else if (state.playhead > state.liveHead) {
        state.playhead = state.liveHead;
      }
      notify();
    }

    if (session && typeof session.subscribe === "function") {
      state.unsubscribeSession = session.subscribe(syncFromSessionFrame);
      const initFrame = session.getFrame();
      if (initFrame) syncFromSessionFrame(initFrame);
    }

    function scheduleNextTick() {
      clearTickTimer();
      if (!state.isPlaying || state.disposed) return;
      const intervalMs = Math.max(120, Math.round(BASE_STEP_INTERVAL_MS / state.speed));
      const gen = state.scrubGeneration;
      state.timerId = scheduleTimer(() => {
        state.timerId = null;
        if (state.disposed || !state.isPlaying || gen !== state.scrubGeneration) return;
        if (isBusy()) {
          // Wait briefly while the PDF document finishes mounting so steps never fly past behind a loading notice.
          state.timerId = scheduleTimer(() => {
            state.timerId = null;
            if (!state.disposed && state.isPlaying && gen === state.scrubGeneration) scheduleNextTick();
          }, 140);
          return;
        }
        if (state.playhead < state.liveHead) {
          const nextIdx = state.playhead + 1;
          state.playhead = nextIdx;
          const frame = session ? session.setPlayhead(nextIdx, { followLive: false }) : null;
          onProjectFrame(frame, { mode: "play", scrubGeneration: state.scrubGeneration });
          notify();
          if (state.playhead < state.liveHead) {
            scheduleNextTick();
          } else {
            state.isPlaying = false;
            notify();
          }
        } else {
          state.isPlaying = false;
          notify();
        }
      }, intervalMs);
    }

    function seek(index) {
      if (state.disposed) return null;
      cancelPendingVisuals("seek");
      state.isPlaying = false;
      state.isPaused = true;
      state.isFollowingLive = false;
      const maxIdx = Math.max(-1, state.liveHead);
      const clamped = maxIdx < 0 ? -1 : Math.max(0, Math.min(maxIdx, Number(index) || 0));
      state.playhead = clamped;
      const frame = session ? session.setPlayhead(clamped, { followLive: false }) : null;
      onProjectFrame(frame, { mode: "seek", scrubGeneration: state.scrubGeneration, isScrubbing: true });
      notify();
      return frame;
    }

    function step(delta = 1) {
      const target = state.playhead < 0 ? 0 : state.playhead + (Number(delta) || 0);
      return seek(target);
    }

    function pause() {
      // ONLY pauses visual presentation! Polling continues accumulating liveHead cleanly (A06, L06).
      if (state.disposed) return getState();
      clearTickTimer();
      state.isPlaying = false;
      state.isPaused = true;
      state.isFollowingLive = false;
      if (session && state.playhead >= 0) {
        session.setPlayhead(state.playhead, { followLive: false });
      }
      notify();
      return getState();
    }

    function resume() {
      if (state.disposed || state.liveHead < 0) return getState();
      state.isPaused = false;
      state.isFollowingLive = false;
      const restarting = state.playhead >= state.liveHead;
      if (restarting) {
        state.playhead = 0;
        cancelPendingVisuals("replay_restart");
      }
      state.isPlaying = true;
      if (restarting) {
        const frame = session ? session.setPlayhead(0, { followLive: false }) : null;
        onProjectFrame(frame, { mode: "play", scrubGeneration: state.scrubGeneration });
      }
      notify();
      scheduleNextTick();
      return getState();
    }

    function goLive() {
      if (state.disposed) return null;
      cancelPendingVisuals("go_live");
      state.isPlaying = false;
      state.isPaused = false;
      state.isFollowingLive = true;
      state.playhead = state.liveHead;
      const frame = session ? session.goLive() : null;
      // Snap ONCE to latest liveHead without burst-replaying intermediate steps (A06)!
      onProjectFrame(frame, { mode: "go_live", scrubGeneration: state.scrubGeneration, snap: true });
      notify();
      return frame;
    }

    function setSpeed(nextSpeed) {
      state.speed = normalizeSpeed(nextSpeed);
      if (state.isPlaying) {
        scheduleNextTick();
      }
      notify();
      return state.speed;
    }

    function subscribe(fn) {
      if (typeof fn !== "function") return () => {};
      state.listeners.add(fn);
      return () => state.listeners.delete(fn);
    }

    function dispose() {
      state.disposed = true;
      clearTickTimer();
      if (state.unsubscribeSession) {
        try { state.unsubscribeSession(); } catch (_) {}
        state.unsubscribeSession = null;
      }
      state.listeners.clear();
    }

    return {
      seek,
      step,
      pause,
      resume,
      goLive,
      setSpeed,
      getState,
      subscribe,
      dispose,
    };
  }

  const exportsObj = {
    ALLOWED_SPEEDS,
    normalizeSpeed,
    formatPlaybackClock,
    parseReliableEpochMs,
    buildTraceDrivenPhases,
    projectAt,
    createPlaybackController,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportsObj;
  }
  if (globalScope) {
    globalScope.ResearchDeskMotionPlayback = exportsObj;
  }
})(typeof window !== "undefined" ? window : globalThis);
