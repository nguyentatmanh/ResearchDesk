/**
 * ResearchDesk — Three-Column Motion Workspace & 7-Role Renderer (PR 2–4)
 *
 * Pure keyed renderers (`renderAgentRail`, `renderActivity`, `renderEvidence`,
 * `renderAgentDetail`, `renderOrchestrationMapV2`, `renderHandoffCard`) plus
 * `animateEvidenceTransfer` (PR 3) and `createMotionWorkspaceController`.
 *
 * Dual-mode: browser global (`window.ResearchDeskMotionWorkspace`) + CommonJS (`module.exports`).
 */

(function (globalScope) {
  "use strict";

  function getArt() {
    if (globalScope && globalScope.ResearchDeskMotionArt) return globalScope.ResearchDeskMotionArt;
    if (typeof require === "function") {
      try { return require("./motion-art.js"); } catch (_) {}
    }
    return {
      roleTheme: (r) => ({ role: r || "supervisor", code: "Hub", label: String(r || "Supervisor"), color: "#004ac6", softBg: "#eff6ff", border: "#bfdbfe", ink: "#1e3a8a", subtitle: "" }),
      renderAvatar: () => "",
      renderIcon: () => "",
    };
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function trunc(str, max = 140) {
    const s = String(str ?? "").replace(/\s+/g, " ").trim();
    if (!s) return "";
    return s.length > max ? s.slice(0, max - 1) + "…" : s;
  }

  function isReducedMotionPreferred() {
    try {
      if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
        return Boolean(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
      }
    } catch (_) {}
    return false;
  }

  function formatDurationMs(ms) {
    if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) return "Chưa có dữ liệu";
    const v = Math.max(0, Number(ms));
    if (v < 1000) return `${Math.round(v)} ms`;
    return `${(v / 1000).toFixed(2)}s`;
  }

  function unitTypeLabel(unitType) {
    const u = String(unitType || "text").toLowerCase();
    if (u === "equation") return "Công thức";
    if (u === "figure" || u === "chart" || u === "diagram") return "Hình/Biểu đồ";
    if (u === "table") return "Bảng";
    return "Đoạn văn";
  }

  function extractionMethodLabel(method) {
    const m = String(method || "").trim().toLowerCase();
    if (!m) return "";
    if (m === "vision") return "Vision";
    if (m === "ocr") return "OCR";
    if (m === "text_layer") return "Text";
    return m;
  }

  /* ==================== KEYED RENDERERS ==================== */

  const waves = '<span class="rdm-waves" aria-hidden="true"><i></i><i></i><i></i><i></i></span>';
  const actionLabels = {
    supervisor: "Đang điều phối", scout: "Đang khảo sát", retrieval: "Đang truy hồi",
    reader: "Đang trích xuất", summarizer: "Đang tổng hợp", fact_checker: "Đang kiểm chứng", writer: "Đang viết",
  };
  const eventTypeLabels = {
    run_started: "Khởi tạo phiên nghiên cứu đa tác tử",
    run_completed: "Hoàn tất tổng hợp & kiểm chứng toàn phiên",
    run_failed: "Lượt nghiên cứu gặp lỗi",
    run_cancelled: "Đã dừng theo yêu cầu người dùng",
    task_created: "Đã xếp hàng tác vụ mới",
    task_started: "Bắt đầu thực thi tác vụ trên tài liệu",
    task_retried: "Thử lại tác vụ sau bước trước",
    task_timed_out: "Tác vụ quá thời gian chờ",
    task_completed: "Hoàn tất bóc tách bằng chứng từ tài liệu",
    node_completed: "Hoàn tất bước xử lý chuyên môn",
    claim_verified: "Thẩm định chéo NLI với bằng chứng gốc",
    peer_handoff: "Bàn giao bằng chứng trực tiếp giữa Agent",
    agent_handoff: "Điều phối chuyển giao kết quả giữa Agent",
  };

  function humanEventSummary(ev) {
    if (!ev || typeof ev !== "object") return "";
    const raw = String(ev.detail || ev.title || "").trim();
    const rawKey = raw.toLowerCase().replace(/\s+/g, "_");
    if (raw && !eventTypeLabels[rawKey] && !/^[a-z0-9_]+$/.test(raw)) return raw;
    if (ev.role === "supervisor" && ev.next_role) {
      if (ev.next_role === "__end__" || ev.next_role === "end") {
        return "Supervisor Hub hoàn tất chu trình điều phối";
      }
      const nextTheme = getArt().roleTheme(ev.next_role);
      if (nextTheme && nextTheme.role !== "supervisor") {
        return `Supervisor điều phối → ${nextTheme.label}`;
      }
    }
    const roleCompletedLabels = {
      scout: "Khảo sát & định vị tài liệu nguồn",
      retrieval: "Truy hồi các đoạn trích liên quan từ PDF",
      reader: "Đọc hiểu & trích xuất công thức / hình ảnh",
      summarizer: "Tổng hợp luận điểm từ bằng chứng gốc",
      fact_checker: "Thẩm định chéo NLI với bằng chứng gốc",
      writer: "Biên soạn & kiểm toán trích dẫn báo cáo",
    };
    const et = String(ev.event_type || rawKey || "").toLowerCase().replace(/\s+/g, "_");
    if (et === "node_completed" && ev.role && roleCompletedLabels[ev.role]) {
      return roleCompletedLabels[ev.role];
    }
    return eventTypeLabels[et] || eventTypeLabels[rawKey] || raw || "Đang xử lý bước thực thi";
  }

  function mmss(seconds) {
    const pad = n => String(Math.floor(n)).padStart(2, "0");
    return pad(seconds / 60) + ":" + pad(seconds % 60);
  }

  function stepTime(frame, ev) {
    const parse = globalScope.ResearchDeskMotionPlayback?.parseReliableEpochMs;
    const start = parse?.(frame.events?.[0]);
    const time = parse?.(ev);
    return start && time >= start ? mmss((time - start) / 1000) : `Bước ${ev?.sequence ?? frame.stepIndex + 1}`;
  }

  function renderQuote(el, item) {
    const quote = item.quote || "Không có đoạn trích văn bản";
    if (!el || el.dataset?.quote === quote) return;
    if (el.dataset) el.dataset.quote = quote;
    el.textContent = quote;
    if (item.unit_type === "equation" && globalScope.katex && item.quote) {
      const trimmed = quote.trim();
      const mathBlock = trimmed.match(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/);
      const isPureLatex = /^(\$\$[\s\S]+\$\$|\$[^$]+\$|\\\[[\s\S]+\\\])$/.test(trimmed);
      if (isPureLatex) {
        globalScope.katex.render(trimmed.replace(/^\$+|\$+$/g, "").replace(/^\\\[|\\\]$/g, ""), el, { throwOnError: false, trust: false });
      } else if (mathBlock && (mathBlock[1] || mathBlock[2])) {
        const expr = (mathBlock[1] || mathBlock[2]).trim();
        const lead = trimmed.slice(0, mathBlock.index).trim();
        const tail = trimmed.slice(mathBlock.index + mathBlock[0].length).trim();
        el.innerHTML = "";
        if (lead) { const s = document.createElement("span"); s.textContent = lead + " "; el.appendChild(s); }
        const mEl = document.createElement("span");
        globalScope.katex.render(expr, mEl, { throwOnError: false, trust: false });
        el.appendChild(mEl);
        if (tail) { const s = document.createElement("span"); s.textContent = " " + tail; el.appendChild(s); }
      }
    }
  }

  const SPECIALIST_ROLE_KEYS = ["scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"];

  function collectDispatchedSpecialistRoles(curEv, art) {
    if (!curEv || typeof curEv !== "object") return [];
    const out = [];
    const add = (raw) => {
      if (!raw || raw === "__end__" || raw === "end") return;
      const norm = art.normalizeRole(raw);
      if (norm && SPECIALIST_ROLE_KEYS.includes(norm) && !out.includes(norm)) {
        out.push(norm);
      }
    };
    if (Array.isArray(curEv.dispatched_tasks)) {
      for (const dt of curEv.dispatched_tasks) add(dt?.role);
    }
    if (Array.isArray(curEv.next_active_roles)) {
      for (const nr of curEv.next_active_roles) add(nr);
    }
    add(curEv.next_role);
    return out;
  }

  function formatRoleList(roleKeys, art, { maxNames = 2 } = {}) {
    const unique = [];
    for (const rk of (Array.isArray(roleKeys) ? roleKeys : [])) {
      const norm = art.normalizeRole(rk);
      if (norm && !unique.includes(norm)) unique.push(norm);
    }
    if (unique.length === 0) return "";
    const labels = unique.map(rk => {
      const t = art.roleTheme(rk);
      return t.shortLabel || t.label || rk;
    });
    if (labels.length <= maxNames) return labels.join(" + ");
    return `${labels.slice(0, maxNames).join(" + ")} +${labels.length - maxNames}`;
  }

  function computeRailFooterSummary(frame, pbState = null) {
    const art = getArt();
    const conc = frame?.concurrency || {};
    const activeCount = Number(conc.activeAgentCount || 0);
    const taskCount = Number(frame?.runningTasks?.length || conc.activeTaskCount || 0);
    const isReplayingStep = Boolean(!frame?.isLive && frame?.allEventCount > 0 && frame?.playhead >= 0 && frame?.playhead < frame?.liveHead);
    const isPlaying = Boolean(pbState?.isPlaying || (frame?.isLive && frame?.isFollowingLive));
    const isPausedReplay = Boolean(isReplayingStep && !isPlaying);
    const curEvRole = frame?.currentEvent?.role ? art.normalizeRole(frame.currentEvent.role) : null;

    const runningRoles = [];
    for (const t of (Array.isArray(frame?.runningTasks) ? frame.runningTasks : [])) {
      const rk = t?.role ? art.normalizeRole(t.role) : null;
      if (rk && !runningRoles.includes(rk)) runningRoles.push(rk);
    }
    if (runningRoles.length === 0 && Array.isArray(conc.roles)) {
      for (const r of conc.roles) {
        const rk = r ? art.normalizeRole(r) : null;
        if (rk && !runningRoles.includes(rk)) runningRoles.push(rk);
      }
    }
    if (runningRoles.length === 0 && Array.isArray(frame?.activeRoles)) {
      for (const r of frame.activeRoles) {
        const rk = r ? art.normalizeRole(r) : null;
        if (rk && !runningRoles.includes(rk)) runningRoles.push(rk);
      }
    }

    const batchRoles = [];
    for (const q of (Array.isArray(frame?.queuedTasks) ? frame.queuedTasks : [])) {
      const rk = q?.role ? art.normalizeRole(q.role) : null;
      if (rk && !batchRoles.includes(rk)) batchRoles.push(rk);
    }
    for (const dr of collectDispatchedSpecialistRoles(frame?.currentEvent, art)) {
      if (!batchRoles.includes(dr)) batchRoles.push(dr);
    }

    const activeRoleKey = runningRoles[0] || curEvRole || null;
    const activeRoleLabel = activeRoleKey ? art.roleTheme(activeRoleKey).label : "";
    const isParallelAgents = Boolean(runningRoles.length >= 2 || activeCount >= 2 || conc.mode === "parallel_agents");
    const isBatchMode = Boolean(!isParallelAgents && (conc.mode === "queued_batch" || conc.mode === "batch_dispatch"));

    let text = "";
    let title = "";
    let stateClass = "is-idle";
    let iconKind = "history";

    if (isParallelAgents) {
      const namesShort = formatRoleList(runningRoles, art, { maxNames: 2 });
      const namesFull = runningRoles.map(rk => art.roleTheme(rk).label).join(", ");
      const countNum = Math.max(activeCount, runningRoles.length, 2);
      title = `${countNum} Agent chạy song song${namesFull ? `: ${namesFull}` : ""}${taskCount > 0 ? ` (${taskCount} tác vụ)` : ""}`;
      if (isPausedReplay) {
        text = namesShort ? `Tạm dừng · ${namesShort}` : `Tạm dừng · ${countNum} Agent song song`;
        stateClass = "is-paused-step";
        iconKind = "pause";
      } else {
        text = namesShort ? `Song song · ${namesShort}` : (conc.label || `${countNum} Agent chạy song song`);
        stateClass = "is-parallel is-duo";
        iconKind = "parallel";
      }
    } else if (isBatchMode) {
      const batchShort = formatRoleList(batchRoles, art, { maxNames: 2 });
      const batchFull = batchRoles.map(rk => art.roleTheme(rk).label).join(", ");
      title = batchFull ? `Cùng đợt xử lý song song: ${batchFull}` : (conc.label || "Cùng đợt xử lý");
      if (isPausedReplay) {
        text = batchShort ? `Tạm dừng · ${batchShort}` : "Tạm dừng · Cùng đợt xử lý";
        stateClass = "is-paused-step";
        iconKind = "pause";
      } else {
        text = batchShort ? `Đợt song song · ${batchShort}` : (conc.label || "Cùng đợt xử lý");
        stateClass = "is-parallel is-duo";
        iconKind = "parallel";
      }
    } else if (activeCount === 1 && taskCount >= 2) {
      title = `${activeRoleLabel || "1 Agent"} đang chạy ${taskCount} tác vụ song song`;
      if (isPausedReplay) {
        text = activeRoleLabel ? `Tạm dừng · ${activeRoleLabel} (×${taskCount})` : `Tạm dừng · 1 Agent · ${taskCount} tác vụ`;
        stateClass = "is-paused-step";
        iconKind = "pause";
      } else {
        text = activeRoleLabel ? `${activeRoleLabel} · ${taskCount} tác vụ` : (conc.label || `1 Agent · ${taskCount} tác vụ`);
        stateClass = "is-active";
        iconKind = "dot";
      }
    } else if (isPausedReplay) {
      const total = Math.max(0, Number(frame?.allEventCount || 0));
      const stepNo = Math.min(total, Math.max(1, Number(frame?.playhead || 0) + 1));
      text = activeRoleLabel ? `Tạm dừng · ${activeRoleLabel}` : `Tạm dừng · Bước ${stepNo}/${total}`;
      title = text;
      stateClass = "is-paused-step";
      iconKind = "pause";
    } else if (activeCount === 1 || frame?.isLive || (isReplayingStep && isPlaying)) {
      text = activeRoleLabel ? `${activeRoleLabel} đang xử lý` : (conc.label && conc.label !== "1 Agent · 1 tác vụ" ? conc.label : "1 Agent đang xử lý");
      title = text;
      stateClass = "is-active";
      iconKind = "dot";
    } else if (frame?.status === "completed") {
      text = "Đã hoàn tất";
      title = text;
      stateClass = "is-done";
      iconKind = "checkCircle";
    } else if (frame?.status === "cancelled") {
      text = "Đã hủy lượt chạy";
      title = text;
      stateClass = "is-err";
      iconKind = "rejected";
    } else if (frame?.status === "failed") {
      text = "Lượt chạy gặp lỗi";
      title = text;
      stateClass = "is-err";
      iconKind = "warn";
    } else {
      text = "Chờ khởi chạy";
      title = text;
      stateClass = "is-idle";
      iconKind = "history";
    }

    return { text, title, stateClass, iconKind };
  }

  function renderAgentRail(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const roleOrder = Array.isArray(frame?.roleOrder)
      ? frame.roleOrder
      : ["supervisor", "scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"];
    const roles = frame?.roles || {};
    const selectedRole = frame?.selection?.role || null;

    const existingMap = new Map();
    if (typeof container.querySelectorAll === "function") {
      container.querySelectorAll(".rdm-agent-card[data-role]").forEach((el) => {
        existingMap.set(el.dataset.role, el);
      });
    }

    roleOrder.forEach((roleKey) => {
      const info = roles[roleKey] || {
        role: roleKey,
        status: "idle",
        statusLabel: "Chờ",
        activeTasks: [],
        queuedTasks: [],
        completedTaskCount: 0,
        evidenceCount: 0,
      };
      const theme = art.roleTheme(roleKey);
      let card = existingMap.get(roleKey);
      const isNew = !card;
      if (!card) {
        card = document.createElement("button");
        card.type = "button";
        card.className = "rdm-agent-card";
        card.dataset.role = roleKey;
        card.style.setProperty("--role-color", theme.color);
        card.style.setProperty("--role-soft", theme.softBg);
        card.style.setProperty("--role-border", theme.border);
        card.style.setProperty("--role-ink", theme.ink);
        card.innerHTML = `
          <span class="rdm-card-sheen" aria-hidden="true"></span>
          <span class="rdm-agent-av">${art.renderAvatar(roleKey, `rail_${roleKey}`, 52)}</span>
          <span class="rdm-agent-meta">
            <span class="rdm-agent-row1">
              <span class="rdm-agent-name"></span>
            </span>
            <span class="rdm-agent-row2">
              <span class="rdm-state-pill"></span>
              <span class="rdm-agent-count"></span>
            </span>
          </span>
          <span class="rdm-agent-state" aria-hidden="true"></span>
        `;
        card.addEventListener("click", () => {
          // Clicking an agent ONLY selects & filters log — NEVER seeks playhead (Section 07)!
          if (typeof handlers.onSelectRole === "function") {
            handlers.onSelectRole(roleKey);
          }
        });
        container.appendChild(card);
      }

      const st = String(info.status || "idle");
      const curEv = frame?.currentEvent || null;
      const curEvRole = curEv?.role ? art.normalizeRole(curEv.role) : null;
      const isActiveStepWindow = Boolean(frame?.allEventCount > 0 && frame?.playhead >= 0 && (frame?.playhead < frame?.liveHead || (frame?.isLive && !frame?.isTerminal)));
      const isParallelBatchRole = Boolean(
        frame?.concurrency?.mode === "parallel_agents" &&
        Array.isArray(frame?.concurrency?.roles) &&
        frame.concurrency.roles.includes(roleKey)
      );
      const isStepActor = (curEvRole === roleKey || isParallelBatchRole) && (st === "running" || isActiveStepWindow);
      card.className = `rdm-agent-card state-${st}${isStepActor ? " is-step-active" : ""}${selectedRole === roleKey ? " is-selected" : ""}`;
      card.setAttribute("aria-pressed", selectedRole === roleKey ? "true" : "false");

      const nameEl = card.querySelector(".rdm-agent-name");
      const mark = card.querySelector(".rdm-agent-state");
      const pillEl = card.querySelector(".rdm-state-pill");
      const cntEl = card.querySelector(".rdm-agent-count");
      if (nameEl && (isNew || nameEl.textContent !== theme.label)) nameEl.textContent = theme.label;
      let subtitle = (st === "running" || isStepActor) ? actionLabels[roleKey]
        : (st === "skipped" ? "Đã bỏ qua"
            : (["idle","completed"].includes(st) ? theme.subtitle : info.statusLabel));
      if (isStepActor && roleKey === "supervisor") {
        const dispatched = collectDispatchedSpecialistRoles(curEv, art);
        if (dispatched.length >= 2) {
          subtitle = `Song song → ${formatRoleList(dispatched, art, { maxNames: 2 })}`;
        } else if (dispatched.length === 1) {
          const nextTheme = art.roleTheme(dispatched[0]);
          subtitle = `Điều phối → ${nextTheme.shortLabel || nextTheme.label}`;
        }
      }
      const histParallelCount = (
        isStepActor &&
        frame?.concurrency?.mode === "multi_task_single_agent" &&
        Array.isArray(frame?.concurrency?.roles) &&
        frame.concurrency.roles.length === 1 &&
        frame.concurrency.roles[0] === roleKey
      ) ? Number(frame.concurrency.activeTaskCount || 0) : 0;
      const n = info.activeTasks?.length || info.queuedTasks?.length || histParallelCount;
      card.title = `${theme.code} · ${theme.label} · ${info.statusLabel} · ${info.evidenceCount || 0} nguồn`;
      card.setAttribute("aria-label", card.title);
      if (pillEl) pillEl.textContent = subtitle;
      if (cntEl) cntEl.textContent = n > 1 ? ` ×${n}` : "";
      const markKey = `${st}:${isStepActor ? 1 : 0}`;
      if (mark && mark.dataset?.status !== markKey) {
        if (mark.dataset) mark.dataset.status = markKey;
        mark.innerHTML = (st === "running" || isStepActor)
          ? waves
          : (st === "completed" ? art.renderIcon("check", 14) : (st === "skipped" ? '<span class="rdm-skip-dash" aria-hidden="true">–</span>' : ""));
      }
    });
  }

  function renderActivity(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const filterRole = frame?.selection?.filterRole || null;
    const events = Array.isArray(frame?.events) ? frame.events : [];
    const acceptedIds = frame?.motionState?.acceptedEventIds || null;
    const currentEventId = frame?.currentEvent?.event_id || null;

    const visibleEvents = events.filter((ev) => {
      if (!ev || typeof ev !== "object") return false;
      if (ev.accepted === false || (acceptedIds && !acceptedIds.has(String(ev.event_id)))) return false;
      if (filterRole && ev.role !== filterRole) return false;
      return true;
    });

    if (visibleEvents.length === 0) {
      container.innerHTML = `<div class="rdm-detail-box"><span class="rdm-quote-text">${
        filterRole ? `Chưa có hoạt động nào của ${esc(art.roleTheme(filterRole).label)}.` : "Chưa có sự kiện thực thi."
      }</span></div>`;
      return;
    }

    const scrollHost = typeof handlers.getScrollHost === "function" ? (handlers.getScrollHost() || container) : container;
    const prevScrollTop = Number(scrollHost.scrollTop || 0);
    const prevGap = Math.max(0, Number(scrollHost.scrollHeight || 0) - prevScrollTop - Number(scrollHost.clientHeight || 0));
    const pinnedBottom = typeof handlers.isPinnedBottom === "function" ? Boolean(handlers.isPinnedBottom()) : (prevGap <= 64);

    const existingByKey = new Map();
    if (typeof container.querySelectorAll === "function") {
      container.querySelectorAll(".rdm-activity-row[data-event-id]").forEach((el) => {
        existingByKey.set(el.dataset.eventId, el);
      });
    }
    const prevRowCount = existingByKey.size;

    const keepIds = new Set(visibleEvents.map((ev) => String(ev.event_id)));
    let removedCount = 0;
    existingByKey.forEach((el, key) => {
      if (!keepIds.has(key) && el.parentNode) {
        removedCount += 1;
        el.remove();
      }
    });

    const indices = new Map(events.map((ev, i) => [String(ev?.event_id), i]));
    const bySequence = new Map();
    for (const item of frame.evidence || []) {
      if (item.first_sequence != null && !bySequence.has(item.first_sequence)) {
        bySequence.set(item.first_sequence, item);
      }
    }
    let addedCount = 0;
    visibleEvents.forEach((ev, idx) => {
      const eid = String(ev.event_id);
      const stepIdx = indices.get(eid);
      const theme = art.roleTheme(ev.role);
      const isCur = currentEventId && String(currentEventId) === eid;
      const handoff = ev.handoff && typeof ev.handoff === "object" ? ev.handoff : null;
      const handoffNote = handoff
        ? ` · ${handoff.isP2P ? "P2P" : "Bàn giao"} ${handoff.sender || "?"} → ${handoff.recipient || "?"} (${
            handoff.status === "accepted" ? "Đã nhận" : (handoff.status === "executed" ? "Đã chuyển" : handoff.status)
          })`
        : "";
      const titleText = `${humanEventSummary(ev)}${handoffNote}`;
      const roundText = Number(ev.round_index || 0) > 0 ? `Vòng ${Number(ev.round_index) + 1}` : "Vòng 1";
      const attText = Number.isInteger(ev.attempt) ? `Lần ${ev.attempt}` : "";

      let row = existingByKey.get(eid);
      if (!row) {
        addedCount += 1;
        row = document.createElement("div");
        row.className = "rdm-activity-row";
        row.dataset.eventId = eid;
        row.innerHTML = `
          <button type="button" class="rdm-act-seek" title="Xem bước này">
            <span class="rdm-act-dot">${art.renderIcon(({reader:"pdf",retrieval:"target",supervisor:"map",writer:"report",fact_checker:"check",scout:"eye"})[ev.role] || "text",16)}</span>
            <span class="rdm-act-role"></span><span class="rdm-act-seq"></span>
          </button>
          <div class="rdm-act-detail"></div>
          <button type="button" class="rdm-act-source" hidden><span></span><small></small></button>`;
        row.querySelector(".rdm-act-seek")?.addEventListener("click", () => handlers.onSeekStep?.(row.step, row.event));
        row.querySelector(".rdm-act-source")?.addEventListener("click", () => handlers.onJumpToEvidence?.(row.source));
      }
      row.step = stepIdx;
      row.event = ev;
      row.source = bySequence.get(ev.sequence);
      row.title = [roundText,attText].filter(Boolean).join(" · ");
      row.className = `rdm-activity-row${isCur ? " is-current" : ""}`;
      row.style.setProperty("--role-color", theme.color);
      row.style.setProperty("--role-soft", theme.softBg);
      const roleBadge = row.querySelector(".rdm-act-role");
      const seqBadge = row.querySelector(".rdm-act-seq");
      const detailEl = row.querySelector(".rdm-act-detail");
      if (roleBadge) roleBadge.innerHTML = esc(theme.label) + (isCur && frame.roles?.[ev.role]?.status === "running" ? waves : "");
      if (seqBadge) seqBadge.textContent = stepTime(frame, ev);
      const source = row.querySelector(".rdm-act-source");
      if (source) {
        source.hidden = !row.source?.quote;
        if (!source.hidden) {
          renderQuote(source.querySelector("span"), row.source);
          const page = row.source.page ? `Trang ${row.source.page}` : "Chưa rõ trang";
          const caption = source.querySelector("small");
          if (caption) caption.innerHTML = `${art.renderIcon("pdf")} ${esc(page)} · ${esc(unitTypeLabel(row.source.unit_type))} ${art.renderIcon("target",16)}`;
        }
      }
      if (detailEl && detailEl.textContent !== titleText) {
        detailEl.textContent = titleText;
      }
      // Place directly into strict chronological top-to-bottom slot (oldest first, newest at bottom)
      if (container.children && typeof container.insertBefore === "function") {
        const curAtIdx = container.children[idx] || null;
        if (curAtIdx !== row) {
          container.insertBefore(row, curAtIdx);
        }
      } else if (!row.parentNode) {
        container.appendChild(row);
      }
    });

    if (prevRowCount === 0 || ((addedCount > 0 || removedCount > 0) && pinnedBottom)) {
      if (typeof scrollHost.scrollHeight === "number" && scrollHost.scrollHeight > 0) {
        scrollHost.scrollTop = scrollHost.scrollHeight;
      }
    } else {
      scrollHost.scrollTop = prevScrollTop;
    }
  }

  function renderEvidence(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const role = frame?.selection?.filterRole;
    const list = (frame?.evidence || []).filter(e => !role || e.origin_role === role || e.role === role);
    const mountedDocId = handlers.getMountedDocId ? handlers.getMountedDocId() : null;
    const unlocatedKeys = handlers.unlocatedKeys instanceof Set ? handlers.unlocatedKeys : new Set();

    if (list.length === 0) {
      container.innerHTML = `<div class="rdm-detail-box"><span class="rdm-quote-text">Chưa có bằng chứng trích xuất ở bước này.</span></div>`;
      return;
    }

    const prevScrollTop = container.scrollTop || 0;
    const existingByKey = new Map();
    if (typeof container.querySelectorAll === "function") {
      container.querySelectorAll(".rdm-evidence-card[data-ev-key]").forEach((el) => {
        existingByKey.set(el.dataset.evKey, el);
      });
    }

    // Optional truncation notice (Section 04)
    let truncNotice = container.querySelector?.(".rdm-trunc-notice") || null;
    if (frame?.kpi?.targetsTruncated) {
      if (!truncNotice) {
        truncNotice = document.createElement("div");
        truncNotice.className = "rdm-detail-box rdm-trunc-notice";
        truncNotice.textContent = "Một số nguồn trích dẫn đã được rút gọn trong gói live; con số đang hiển thị không phải tổng toàn lượt.";
        container.prepend ? container.prepend(truncNotice) : container.appendChild(truncNotice);
      }
    } else if (truncNotice && truncNotice.parentNode) {
      truncNotice.remove();
    }

    const keepKeys = new Set();
    list.forEach((item) => {
      const key = String(item.key || item.evidence_id || item.source_unit_id || `${item.document_id}:${item.page}`);
      keepKeys.add(key);

      let card = existingByKey.get(key);
      if (!card) {
        card = document.createElement("div");
        card.className = "rdm-evidence-card";
        card.dataset.evKey = key;
        card.innerHTML = `
          <div class="rdm-card-head rdm-ev-badges"></div>
          <div class="rdm-quote-text rdm-ev-quote"></div>
          <div class="rdm-claim-list rdm-ev-claims" hidden></div>
          <div class="rdm-card-head">
            <span class="rdm-badge rdm-ev-source"></span>
            <button type="button" class="rdm-inline-btn rdm-ev-jump">Mở nguồn</button>
          </div>
        `;
        const jumpBtn = card.querySelector(".rdm-ev-jump");
        if (jumpBtn) {
          jumpBtn.addEventListener("click", () => {
            if (typeof handlers.onJumpToEvidence === "function") {
              handlers.onJumpToEvidence(card.source);
            }
          });
        }
        container.appendChild(card);
      }

      card.source = item;
      const roleForTint = item.origin_role || item.role || "retrieval";
      const tintTheme = art.roleTheme(roleForTint);
      if (card.style && typeof card.style.setProperty === "function") {
        card.style.setProperty("--role-color", tintTheme.color);
        card.style.setProperty("--role-soft", tintTheme.softBg);
      }
      const badgesEl = card.querySelector(".rdm-ev-badges");
      if (badgesEl) {
        const parts = [];
        parts.push(`<span class="rdm-badge">${esc(unitTypeLabel(item.unit_type))}</span>`);
        const meth = extractionMethodLabel(item.extraction_method);
        if (meth) parts.push(`<span class="rdm-badge">${esc(meth)}</span>`);
        if (item.origin_role) {
          const ot = art.roleTheme(item.origin_role);
          parts.push(`<span class="rdm-badge" style="background:${ot.softBg};color:${ot.ink}">${esc(ot.label)}</span>`);
        }

        // Verification verdict badge — strictly independent from citation badge (R01, R02)!
        if (item.verdict === "CONTRADICT" || item.verification_state === "rejected") {
          parts.push(`<span class="rdm-badge tone-rejected">✕ Mâu thuẫn</span>`);
        } else if (item.verdict === "SUPPORT" || item.verification_state === "verified") {
          parts.push(`<span class="rdm-badge tone-verified">✓ Đã kiểm chứng</span>`);
        } else if (item.verdict === "NOT_ENOUGH_INFO") {
          parts.push(`<span class="rdm-badge tone-nei">? Chưa đủ dữ kiện</span>`);
        } else {
          parts.push(`<span class="rdm-badge">Chờ kiểm chứng</span>`);
        }

        if (item.is_cited === true) {
          parts.push(`<span class="rdm-badge tone-cited">Có trích dẫn</span>`);
        }

        const isOtherPdf = Boolean(
          mountedDocId &&
          item.document_id &&
          String(mountedDocId).toLowerCase() !== String(item.document_id).toLowerCase()
        );
        if (isOtherPdf) {
          parts.push(`<span class="rdm-badge tone-offscreen">PDF khác</span>`);
        }
        if (unlocatedKeys.has(key)) {
          parts.push(`<span class="rdm-badge tone-nei">Chưa định vị trên PDF</span>`);
        }
        badgesEl.innerHTML = parts.join("");
      }

      const quoteEl = card.querySelector(".rdm-ev-quote");
      renderQuote(quoteEl, item);

      const claimsEl = card.querySelector(".rdm-ev-claims");
      const claims = Array.isArray(item.claim_results) ? item.claim_results : [];
      if (claimsEl) {
        if (claims.length > 0) {
          claimsEl.hidden = false;
          claimsEl.innerHTML = claims.map((c) => {
            const vLabel = c.verdict === "CONTRADICT"
              ? "✕ Mâu thuẫn"
              : (c.verdict === "SUPPORT" ? "✓ Ủng hộ" : "? Chưa đủ dữ kiện");
            const cid = c.claim_id ? `${esc(c.claim_id)}: ` : "";
            const rat = c.rationale ? ` — ${esc(trunc(c.rationale, 110))}` : "";
            return `<div><strong>${cid}${esc(vLabel)}</strong>${rat}</div>`;
          }).join("");
        } else {
          claimsEl.hidden = true;
          claimsEl.innerHTML = "";
        }
      }

      const srcEl = card.querySelector(".rdm-ev-source");
      if (srcEl) {
        const docLabel = item.doc_name || item.document_id || "Chưa xác định tệp";
        const pageLabel = item.page ? `Tr.${item.page}` : "Chưa có trang";
        const srcText = `${trunc(docLabel, 26)} · ${pageLabel}`;
        if (srcEl.textContent !== srcText) srcEl.textContent = srcText;
      }
    });

    existingByKey.forEach((el, k) => {
      if (!keepKeys.has(k) && el.parentNode) el.remove();
    });
    container.scrollTop = prevScrollTop;
  }

  function renderAgentDetail(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const roleKey = frame?.selection?.role || frame?.activeRoles?.[0] || frame?.currentEvent?.role || "supervisor";
    const info = frame?.roles?.[roleKey] || null;
    const theme = art.roleTheme(roleKey);
    const events = Array.isArray(frame?.events) ? frame.events : [];
    const lastStepIdx = (() => {
      for (let i = events.length - 1; i >= 0; i--) {
        if (events[i] && events[i].role === roleKey) return i;
      }
      return -1;
    })();
    const lastEv = lastStepIdx >= 0 ? events[lastStepIdx] : null;
    const roleEvidence = (Array.isArray(frame?.evidence) ? frame.evidence : []).filter(
      e => e && (e.origin_role === roleKey || e.role === roleKey)
    );

    const activeTask = info?.activeTasks?.[0] || info?.queuedTasks?.[0] || info?.waitingRetryTasks?.[0] || null;
    const taskIdText = activeTask?.task_id || lastEv?.task_id || "Chưa có dữ liệu";
    const roundText = info ? `Vòng ${(info.roundIndex || 0) + 1}` : "Chưa có dữ liệu";
    const attemptText = Number.isInteger(activeTask?.attempt)
      ? `Lần ${activeTask.attempt}`
      : (Number.isInteger(lastEv?.attempt) ? `Lần ${lastEv.attempt}` : "Chưa có dữ liệu");
    const inputText = info?.latestInput || "Chưa có dữ liệu";
    const outputText = info?.latestOutput || (lastEv?.detail ? trunc(lastEv.detail, 180) : "Chưa có dữ liệu");
    const durationText = formatDurationMs(info?.durationMs ?? lastEv?.duration_ms ?? null);

    container.innerHTML = `
      <div class="rdm-detail-box">
        <div class="rdm-card-head">
          <div style="display:flex;align-items:center;gap:8px;min-width:0;">
            ${art.renderAvatar(roleKey, `detail_${roleKey}`)}
            <div style="min-width:0;">
              <div style="font-weight:600;color:var(--ink,#1f2937);">${esc(theme.code)} · ${esc(theme.label)}</div>
              <div style="font-size:11.5px;color:var(--muted,#6b7280);">${esc(theme.subtitle)}</div>
            </div>
          </div>
          <span class="rdm-state-pill st-${esc(info?.status || "idle")}">${esc(info?.statusLabel || "Chờ")}</span>
        </div>
        <div><strong>Tác vụ:</strong> <span>${esc(taskIdText)}</span></div>
        <div><strong>Vòng / Lần thử:</strong> <span>${esc(roundText)} · ${esc(attemptText)}</span></div>
        <div><strong>Thời gian:</strong> <span>${esc(durationText)}</span></div>
        <div><strong>Đầu vào quan sát:</strong> <div class="rdm-quote-text">${esc(inputText)}</div></div>
        <div><strong>Đầu ra quan sát:</strong> <div class="rdm-quote-text">${esc(outputText)}</div></div>
        <div><strong>Nguồn liên quan (${roleEvidence.length}):</strong> ${
          roleEvidence.length > 0
            ? roleEvidence.slice(0, 4).map(e => `<span class="rdm-badge">${esc(trunc(e.doc_name || e.document_id || "PDF", 18))} · Tr.${e.page}</span>`).join(" ")
            : `<span>Chưa có dữ liệu</span>`
        }</div>
        ${lastStepIdx >= 0 ? `<button type="button" class="rdm-inline-btn" data-detail-seek="${lastStepIdx}">Xem bước này</button>` : ""}
      </div>
    `;
    const seekBtn = container.querySelector("[data-detail-seek]");
    if (seekBtn) {
      seekBtn.addEventListener("click", () => {
        if (typeof handlers.onSeekStep === "function") {
          handlers.onSeekStep(lastStepIdx, lastEv);
        }
      });
    }
  }

  function renderHandoffCard(handoff) {
    if (!handoff || !handoff.sender || !handoff.recipient || !handoff.shouldDrawArc) return "";
    const art = getArt();
    const fromT = art.roleTheme(handoff.sender);
    const toT = art.roleTheme(handoff.recipient);
    const statusTxt = handoff.status === "accepted" ? "Đã nhận" : "Đã chuyển";
    const evCount = Array.isArray(handoff.evidenceRefs) ? handoff.evidenceRefs.length : (handoff.evidenceCount || 0);
    const countPart = evCount > 0 ? ` · ${evCount} bằng chứng` : "";
    return `
      <div class="rdm-handoff-banner" data-handoff-key="${esc(handoff.dedupeKey || "")}">
        <span><strong>${handoff.isP2P ? "Bàn giao P2P" : "Điều phối"}:</strong> ${esc(fromT.code)} ${esc(fromT.label)} → ${esc(toT.code)} ${esc(toT.label)} (${esc(statusTxt)}${esc(countPart)})</span>
        <span class="rdm-badge">${esc(trunc(handoff.reason || statusTxt, 48))}</span>
      </div>
    `;
  }

  function renderOrchestrationMapV2(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const roles = frame?.roles || {};
    const specialistRoles = ["scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"];
    const confirmedHandoffs = (Array.isArray(frame?.handoffs) ? frame.handoffs : []).filter(
      h => h && h.shouldDrawArc && h.sender && h.recipient
    );
    const latestHandoff = confirmedHandoffs.length > 0 ? confirmedHandoffs[confirmedHandoffs.length - 1] : null;
    const curEv = frame?.currentEvent || frame?.latestAcceptedEvent || null;
    const curEvRole = curEv?.role ? art.normalizeRole(curEv.role) : null;
    const curEvType = String(curEv?.event_type || "").toLowerCase();
    const curActionLow = String(curEv?.action || "").toLowerCase();
    const atRunEnd = Boolean(frame?.allEventCount > 0 && frame?.playhead >= frame?.liveHead);
    const hasRunningTasks = Array.isArray(frame?.runningTasks) && frame.runningTasks.length > 0;
    const isTerminalStatus = frame?.isTerminal || frame?.status === "completed" || frame?.status === "failed" || frame?.status === "cancelled";
    const isRunFinishedStep = Boolean(
      curEvType === "run_completed" ||
      curEvType === "run_failed" ||
      curEvType === "run_cancelled" ||
      curEv?.next_role === "__end__" ||
      curEv?.next_role === "end" ||
      (atRunEnd && !hasRunningTasks && isTerminalStatus)
    );
    const isReturnEvent = !isRunFinishedStep && (
      curEvType === "task_completed" ||
      curEvType === "node_completed" ||
      curEvType === "claim_verified"
    );

    // Detect explicit Hub -> Specialist dispatch (`dispatched_tasks`, `next_active_roles`, `next_role`)!
    const dispatchedRoles = new Set();
    if (!isRunFinishedStep && curEvRole === "supervisor") {
      collectDispatchedSpecialistRoles(curEv, art).forEach(r => dispatchedRoles.add(r));
    }

    // Check if the current step IS a direct handoff (e.g. `agent_handoff`, `agent_handoff_received`, `peer_handoff`)
    const curHandoff = curEv?.handoff && curEv.handoff.shouldDrawArc && curEv.handoff.sender && curEv.handoff.recipient
      ? curEv.handoff
      : null;

    // Determine currently active roles (real running tasks + Hub dispatch target + active specialist step + handoff endpoints)
    const activeRoleSet = new Set();
    for (const sr of specialistRoles) {
      const info = roles[sr] || {};
      if ((info.activeTasks?.length || 0) > 0 || info.status === "running") {
        activeRoleSet.add(sr);
      }
    }
    dispatchedRoles.forEach(r => activeRoleSet.add(r));
    if (!isRunFinishedStep && frame?.concurrency?.mode === "parallel_agents" && Array.isArray(frame.concurrency.roles)) {
      frame.concurrency.roles.forEach(r => {
        const nr = art.normalizeRole(r);
        if (nr && specialistRoles.includes(nr)) activeRoleSet.add(nr);
      });
    }
    if (curEvRole && curEvRole !== "supervisor" && !isRunFinishedStep && !curHandoff) {
      activeRoleSet.add(curEvRole);
    }

    // Deterministic SVG viewBox 1000x620 matching exact node percentages (NEVER 0x0 on tab reveal!)
    const VB_W = 1000;
    const VB_H = 620;
    const nodePos = { supervisor: { xPct: 50, yPct: 50, cx: 500, cy: 310 } };
    specialistRoles.forEach((key, idx) => {
      const angle = (Math.PI * idx) / 3;
      const xPct = 50 + 38.5 * Math.sin(angle);
      const yPct = 50 - 37.5 * Math.cos(angle);
      nodePos[key] = { xPct, yPct, cx: (xPct / 100) * VB_W, cy: (yPct / 100) * VB_H };
    });

    const isHubTransmitting = activeRoleSet.size > 0 || (curEvRole === "supervisor" && !isRunFinishedStep);
    const reduced = isReducedMotionPreferred() || Boolean(typeof document !== "undefined" && document.getElementById("rdMotionWorkspace")?.dataset?.reduced === "true");
    const mapMode = handlers.mapMode === "classic" ? "classic" : "orbital";

    // Build SVG edges + animated glowing energy packets + midpoint flow badges
    let paths = "";
    const flowPills = [];
    const hubPt = nodePos.supervisor;

    for (const sr of specialistRoles) {
      const targetPt = nodePos[sr];
      const roleInfo = roles[sr] || {};
      const theme = art.roleTheme(sr);
      const isLiveRunning = (roleInfo.activeTasks?.length || 0) > 0 || roleInfo.status === "running";
      const isDispatched = dispatchedRoles.has(sr);
      const isCurrentActor = curEvRole === sr;
      const isFlowing = activeRoleSet.has(sr);
      const isDone = roleInfo.status === "completed";

      if (!isFlowing) {
        const dStatic = `M ${hubPt.cx.toFixed(1)} ${hubPt.cy.toFixed(1)} L ${targetPt.cx.toFixed(1)} ${targetPt.cy.toFixed(1)}`;
        paths += `<path class="rdm-map-edge${isDone ? " is-done" : ""}" stroke="${isDone ? "#9bb3dc" : "#cdd6e6"}" d="${dStatic}"/>`;
        continue;
      }

      // Direction: Hub dispatch or live start = Supervisor -> Agent; completed specialist step = Agent -> Supervisor
      const goingBackToHub = Boolean(!isDispatched && isCurrentActor && !isLiveRunning && isReturnEvent);
      const fromPt = goingBackToHub ? targetPt : hubPt;
      const toPt = goingBackToHub ? hubPt : targetPt;
      const dFlow = `M ${fromPt.cx.toFixed(1)} ${fromPt.cy.toFixed(1)} L ${toPt.cx.toFixed(1)} ${toPt.cy.toFixed(1)}`;

      // Subtle glowing halo line + vibrant animated dashed energy stream + 2 staggered glowing packets
      paths += `<path class="rdm-map-edge-glow" stroke="${theme.color}" d="${dFlow}"/>`;
      paths += `<path class="rdm-map-edge is-active" stroke="${theme.color}" d="${dFlow}"/>`;
      if (!reduced) {
        paths += `<circle class="rdm-map-packet" r="6.5" fill="${theme.color}" stroke="#ffffff" stroke-width="2.2"><animateMotion dur="1.35s" repeatCount="indefinite" path="${dFlow}"/></circle>`;
        paths += `<circle class="rdm-map-packet" r="4.5" fill="${theme.light || theme.color}" stroke="#ffffff" stroke-width="1.6" opacity="0.85"><animateMotion dur="1.35s" begin="0.675s" repeatCount="indefinite" path="${dFlow}"/></circle>`;
      }

      // Dedicated collision-free pill coordinates per spoke so pills NEVER overlap Hub ("Supervisor"), subtitles, or neighbor cards
      const SPOKE_PILL_POS = {
        scout:        { x: 50.0, y: 31.5 },
        retrieval:    { x: 66.5, y: 32.5 },
        reader:       { x: 79.5, y: 51.2 },
        summarizer:   { x: 50.0, y: 71.5 },
        fact_checker: { x: 20.5, y: 51.2 },
        writer:       { x: 33.5, y: 32.5 },
      };
      const pillCoords = SPOKE_PILL_POS[sr] || {
        x: (hubPt.xPct + targetPt.xPct) / 2,
        y: (hubPt.yPct + targetPt.yPct) / 2,
      };
      const midX = pillCoords.x.toFixed(1);
      const midY = pillCoords.y.toFixed(1);
      const refCount = isCurrentActor ? (Array.isArray(curEv?.evidence_refs) ? curEv.evidence_refs.length : 0) : 0;
      const claimCount = isCurrentActor ? (Array.isArray(curEv?.claim_verifications) ? curEv.claim_verifications.length : 0) : 0;
      const isParallelFlow = dispatchedRoles.size >= 2 || activeRoleSet.size >= 2;
      let pillLabel = goingBackToHub ? `Trả kết quả → Hub` : `Điều phối → ${theme.shortLabel}`;
      if (isDispatched && (dispatchedRoles.size >= 2 || (curActionLow === "supervisor_hub_dispatched" && String(curEv?.next_node || "").includes("parallel")))) {
        pillLabel = `Song song → ${theme.shortLabel}`;
      } else if (!goingBackToHub && isParallelFlow && isLiveRunning) {
        pillLabel = `Song song · ${theme.shortLabel}`;
      } else if (goingBackToHub && refCount > 0) {
        pillLabel = `+${refCount} nguồn → Hub`;
      } else if (goingBackToHub && claimCount > 0) {
        pillLabel = `Kiểm chứng NLI → Hub`;
      } else if (goingBackToHub && sr === "writer") {
        pillLabel = `Xuất báo cáo → Hub`;
      }

      flowPills.push(
        `<div class="rdm-map-flow-pill" style="left:${midX}%;top:${midY}%;--pill-color:${theme.color};--pill-soft:${theme.softBg}">${esc(pillLabel)}</div>`
      );
    }

    // Draw curved handoff arc: vibrant animated beam + packets ONLY on the active handoff step;
    // past completed handoffs stay subtle, static, and bowed wide so they never mimic parallel active beams!
    const handoffsToDraw = confirmedHandoffs.slice(-2);
    const handoffActiveNodes = new Set();
    for (const h of handoffsToDraw) {
      const fromKey = art.normalizeRole(h.sender);
      const toKey = art.normalizeRole(h.recipient);
      const fromPt = nodePos[fromKey];
      const toPt = nodePos[toKey];
      if (!fromPt || !toPt || fromKey === toKey) continue;
      const isCurHandoff = Boolean(
        (curEv?.event_id && h.event_id && String(curEv.event_id) === String(h.event_id)) ||
        (curHandoff && curHandoff.dedupeKey && h.dedupeKey === curHandoff.dedupeKey)
      );
      if (isCurHandoff) {
        handoffActiveNodes.add(fromKey);
        handoffActiveNodes.add(toKey);
      }
      const midXRaw = (fromPt.cx + toPt.cx) / 2;
      const midYRaw = (fromPt.cy + toPt.cy) / 2;
      const nearHubCenter = Math.hypot(midXRaw - hubPt.cx, midYRaw - hubPt.cy) < 90;
      const mx = nearHubCenter ? midXRaw - 135 : (midXRaw + (fromPt.cy > toPt.cy ? -55 : 55));
      const my = nearHubCenter ? midYRaw - 115 : (midYRaw - 42);
      const dArc = `M ${fromPt.cx.toFixed(1)} ${fromPt.cy.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)}, ${toPt.cx.toFixed(1)} ${toPt.cy.toFixed(1)}`;
      const arcColor = h.isP2P ? "#9355df" : "#295af5";
      if (isCurHandoff) {
        paths += `<path class="rdm-map-edge-glow" stroke="${arcColor}" d="${dArc}" opacity="0.35"/>`;
        paths += `<path class="rdm-map-edge is-handoff${h.isP2P ? " is-p2p" : ""} is-active" stroke="${arcColor}" d="${dArc}"/>`;
        if (!reduced) {
          paths += `<circle class="rdm-map-packet" r="6.5" fill="${arcColor}" stroke="#ffffff" stroke-width="2.2"><animateMotion dur="1.45s" repeatCount="indefinite" path="${dArc}"/></circle>`;
          paths += `<circle class="rdm-map-packet" r="4.5" fill="#ffffff" stroke="${arcColor}" stroke-width="2"><animateMotion dur="1.45s" begin="0.72s" repeatCount="indefinite" path="${dArc}"/></circle>`;
        }
        const pxPct = (((fromPt.cx + 2 * mx + toPt.cx) / 4) / VB_W * 100).toFixed(1);
        const pyPct = (((fromPt.cy + 2 * my + toPt.cy) / 4) / VB_H * 100).toFixed(1);
        const evCnt = h.evidenceCount || (Array.isArray(h.evidenceRefs) ? h.evidenceRefs.length : 0);
        const channel = h.isP2P ? "P2P" : "Bàn giao";
        const label = evCnt > 0 ? `${channel} · ${evCnt} nguồn` : `${channel} → ${art.roleTheme(toKey).shortLabel}`;
        flowPills.push(
          `<div class="rdm-map-flow-pill is-handoff" style="left:${pxPct}%;top:${pyPct}%;--pill-color:${arcColor};--pill-soft:#f6efff">${esc(label)}</div>`
        );
      } else {
        paths += `<path class="rdm-map-edge is-handoff-past${h.isP2P ? " is-p2p" : ""}" stroke="${arcColor}" d="${dArc}"/>`;
      }
    }

    const renderNode = (key) => {
      const theme = art.roleTheme(key);
      const info = roles[key] || {};
      const st = String(info.status || "idle");
      const pos = nodePos[key];
      const isStepActive = key === "supervisor"
        ? isHubTransmitting
        : (activeRoleSet.has(key) || handoffActiveNodes.has(key));
      const doneCheck = st === "completed" && !isStepActive
        ? `<i class="rdm-map-check" aria-hidden="true">${art.renderIcon("check", 13)}</i>`
        : (st === "skipped" && !isStepActive
            ? `<i class="rdm-map-skip" aria-hidden="true" title="Đã bỏ qua">–</i>`
            : "");
      const subLabel = isStepActive
        ? (key === "supervisor"
            ? (dispatchedRoles.size >= 2
                ? `Song song (${dispatchedRoles.size} Agent)`
                : (activeRoleSet.size >= 2 && dispatchedRoles.size === 0
                    ? `Song song (${activeRoleSet.size} Agent)`
                    : "Đang điều phối"))
            : (dispatchedRoles.has(key) ? "Nhận lệnh từ Hub" : (actionLabels[key] || theme.runningSubtitle || "Đang xử lý")))
        : (st === "completed" ? "Hoàn tất" : (st === "skipped" ? "Đã bỏ qua" : theme.subtitle));
      return `<button type="button" class="rdm-map-node state-${esc(st)}${isStepActive ? " is-step-active" : ""}" data-map-role="${key}"
        aria-pressed="${key === frame.selection?.role}" title="${esc(info.statusLabel || theme.subtitle)}"
        style="left:${pos.xPct.toFixed(2)}%;top:${pos.yPct.toFixed(2)}%;--role-color:${theme.color};--role-soft:${theme.softBg};--role-border:${theme.border}">
        <span>${art.renderAvatar(key, "map_" + key, 56)}${doneCheck}</span>
        <strong>${esc(theme.label)}</strong>
        <em class="rdm-map-sub">${esc(subLabel)}</em>
      </button>`;
    };

    const captionText = humanEventSummary(curEv) || frame.concurrency?.label || "Bấm Phát hoặc chọn từng bước ở thanh dưới để xem luồng điều phối giữa 7 Agent.";

    container.innerHTML = `
      <div class="rdm-panel-head rdm-map-head">
        <span class="rdm-map-head-title">Sơ đồ điều phối</span>
        <div class="rdm-map-mode-switch" role="group" aria-label="Chọn giao diện sơ đồ Agent">
          <button type="button" class="rdm-map-mode-btn${mapMode === "orbital" ? " active" : ""}" data-rdm-map-mode="orbital" aria-pressed="${mapMode === "orbital"}">Vòng điều phối</button>
          <button type="button" class="rdm-map-mode-btn${mapMode === "classic" ? " active" : ""}" data-rdm-map-mode="classic" aria-pressed="${mapMode === "classic"}">Sơ đồ S-Curve</button>
        </div>
        <span class="rdm-map-head-time">${frame.currentEvent ? esc(stepTime(frame, frame.currentEvent)) : ""}</span>
      </div>
      <div class="rdm-map-canvas"${mapMode === "classic" ? " hidden" : ""}>
        <svg class="rdm-map-svg" viewBox="0 0 ${VB_W} ${VB_H}" preserveAspectRatio="none" aria-hidden="true">${paths}</svg>
        <div class="rdm-map-flow-layer" aria-hidden="true">${flowPills.join("")}</div>
        ${renderNode("supervisor")}
        ${specialistRoles.map(renderNode).join("")}
      </div>
      <div class="rdm-map-note"${mapMode === "classic" ? " hidden" : ""}>${latestHandoff && curEv?.handoff ? renderHandoffCard(latestHandoff) : esc(captionText)}</div>
    `;

    // Bind click -> select role (never seeks playhead directly)
    if (typeof container.querySelectorAll === "function") {
      container.querySelectorAll("[data-map-role]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (typeof handlers.onSelectRole === "function") {
            handlers.onSelectRole(btn.dataset.mapRole);
          }
        });
      });
      container.querySelectorAll("[data-rdm-map-mode]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (typeof handlers.onChangeMapMode === "function") {
            handlers.onChangeMapMode(btn.dataset.rdmMapMode);
          }
        });
      });
    }
  }

  function renderHandoffOverlay(container, frame) {
    if (!container) return;
    const curEv = frame?.currentEvent || null;
    const rawH = curEv?.handoff && typeof curEv.handoff === "object" ? curEv.handoff : null;
    const matching = rawH
      ? (frame?.handoffs || []).find(h => h && h.shouldDrawArc && h.sender && h.recipient && (
          (rawH.dedupeKey && h.dedupeKey === rawH.dedupeKey) ||
          (h.event_id && curEv.event_id && String(h.event_id) === String(curEv.event_id))
        ))
      : null;
    if (!matching) {
      container.hidden = true;
      container.innerHTML = "";
      return;
    }
    const art = getArt();
    const fromT = art.roleTheme(matching.sender);
    const toT = art.roleTheme(matching.recipient);
    const evIds = Array.isArray(matching.evidenceRefs) && matching.evidenceRefs.length > 0
      ? matching.evidenceRefs.slice(0, 3)
      : [];
    const evCount = evIds.length || matching.evidenceCount || 0;
    const title = evCount > 0
      ? `Chuyển ${evCount} bằng chứng cho ${toT.label}`
      : `${fromT.label} bàn giao cho ${toT.label}`;
    const pillsHtml = evIds.length > 0
      ? `<div class="rdm-handoff-pills">${evIds.map(id => `<span class="rdm-handoff-pill">${esc(String(id))}</span>`).join("")}</div>`
      : (matching.reason ? `<div class="rdm-handoff-pills"><span class="rdm-handoff-pill">${esc(trunc(matching.reason, 42))}</span></div>` : "");
    container.hidden = false;
    container.innerHTML = `
      <div class="rdm-handoff-card-float" data-handoff-key="${esc(matching.dedupeKey || "")}">
        <div class="rdm-handoff-sender">${art.renderAvatar(matching.sender, `ho_from_${matching.sender}`, 42)}</div>
        <div class="rdm-handoff-center">
          <div class="rdm-handoff-title">${esc(title)}</div>
          ${pillsHtml}
        </div>
        <div class="rdm-handoff-receiver">${art.renderAvatar(matching.recipient, `ho_to_${matching.recipient}`, 42)}</div>
      </div>
    `;
  }

  /* ==================== PR 3: EVIDENCE TRANSFER FLYING EFFECT ==================== */

  const activeFlyClones = new Set();

  function animateEvidenceTransfer({
    sourceRect = null,
    targetRect = null,
    label = "",
    color = "#004ac6",
    effectKey = "",
    session = null,
    isScrubbing = false,
    durationMs = 240,
  } = {}) {
    // Always skip animation if scrubbing, hidden tab, reduced motion, offscreen rects, or already played!
    if (isScrubbing || isReducedMotionPreferred()) return false;
    if (typeof document === "undefined" || document.hidden) return false;
    if (!sourceRect || !targetRect) return false;
    if (sourceRect.width <= 0 || sourceRect.height <= 0 || targetRect.width <= 0 || targetRect.height <= 0) return false;
    const vw = typeof window !== "undefined" ? (window.innerWidth || 1280) : 1280;
    const vh = typeof window !== "undefined" ? (window.innerHeight || 800) : 800;
    const inViewport = (r) => r.right >= 0 && r.bottom >= 0 && r.left <= vw && r.top <= vh;
    if (!inViewport(sourceRect) || !inViewport(targetRect)) return false;

    if (session && effectKey && typeof session.markEffectPlayed === "function") {
      if (!session.markEffectPlayed("transfer", effectKey)) return false;
    }

    // Under burst load, shorten/complete older active animations immediately so DOM stays lean
    if (activeFlyClones.size >= 3) {
      for (const oldEl of Array.from(activeFlyClones)) {
        if (oldEl && oldEl.parentNode) oldEl.remove();
        activeFlyClones.delete(oldEl);
      }
    }

    const clone = document.createElement("div");
    clone.className = "rdm-fly-card";
    clone.setAttribute("aria-hidden", "true");
    if (clone.style && typeof clone.style.setProperty === "function") {
      clone.style.setProperty("--fly-color", color || "#285ef0");
    }
    clone.style.left = `${Math.round(sourceRect.left)}px`;
    clone.style.top = `${Math.round(sourceRect.top)}px`;
    clone.style.opacity = "0.96";
    clone.textContent = trunc(label || "Bằng chứng", 36);
    document.body.appendChild(clone);
    activeFlyClones.add(clone);

    const dx = Math.round(targetRect.left - sourceRect.left);
    const dy = Math.round(targetRect.top - sourceRect.top);
    const dur = Math.max(80, Math.min(360, Number(durationMs) || 240));

    if (typeof clone.animate === "function") {
      const anim = clone.animate(
        [
          { transform: "translate3d(0px, 0px, 0) scale(1)", opacity: 0.96 },
          { transform: `translate3d(${Math.round(dx * 0.5)}px, ${Math.round(dy * 0.5 - 18)}px, 0) scale(0.95)`, opacity: 0.92 },
          { transform: `translate3d(${dx}px, ${dy}px, 0) scale(0.86)`, opacity: 0.1 },
        ],
        { duration: dur, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "forwards" }
      );
      const cleanup = () => {
        if (clone.parentNode) clone.remove();
        activeFlyClones.delete(clone);
      };
      anim.onfinish = cleanup;
      anim.oncancel = cleanup;
    } else {
      setTimeout(() => {
        if (clone.parentNode) clone.remove();
        activeFlyClones.delete(clone);
      }, dur);
    }
    return true;
  }

  /* ==================== WORKSPACE V2 CONTROLLER (MOUNT / UNMOUNT / SYNC) ==================== */

  function createMotionWorkspaceController(options = {}) {
    const session = options.session || null;
    const playback = options.playback || null;
    const onSwitchPane = typeof options.onSwitchPane === "function" ? options.onSwitchPane : () => {};
    const onJumpToEvidence = typeof options.onJumpToEvidence === "function" ? options.onJumpToEvidence : () => {};
    const onRequestResearchView = typeof options.onRequestResearchView === "function" ? options.onRequestResearchView : () => {};
    const onRollbackLegacy = typeof options.onRollbackLegacy === "function" ? options.onRollbackLegacy : () => {};
    const getMountedDocId = typeof options.getMountedDocId === "function" ? options.getMountedDocId : () => null;

    const state = {
      mounted: false,
      centerPane: "pdf", // "pdf" | "map" | "report"
      mapMode: (() => {
        try {
          return localStorage.getItem("rdm.mapMode") === "classic" ? "classic" : "orbital";
        } catch (_) {
          return "orbital";
        }
      })(),
      inspectorTab: "activity", // "activity" | "evidence" | "detail"
      mobileCol: "center", // "rail" | "center" | "inspector"
      unlocatedKeys: new Set(),
      unsubscribeSession: null,
      unsubscribePlayback: null,
      listeners: [],
      resizeObserver: null,
      originalParents: new Map(),
      lastFrame: null,
      writerTypewriter: null,
      animatedReportRuns: new Set(),
      waitingReportRunId: null,
      pendingWriterReplay: false,
      writerManualScroll: false,
      dockRunId: null,
      dockCollapsed: false,
      dockWaitingRunId: null,
      dockTypewriter: null,
      dockSignature: null,
      dockAnimatedRuns: new Set(),
      dockManualScroll: false,
      activityPinnedBottom: true,
      liveClockTimer: null,
      liveWallRunId: null,
      liveWallStartMs: 0,
    };

    function getEls() {
      return {
        root: document.getElementById("rdMotionWorkspace"),
        centerHost: document.getElementById("rdMotionCenterHost"),
        railList: document.getElementById("rdMotionAgentRail"),
        concurrencyBadge: document.getElementById("rdMotionConcurrencyBadge"),
        statusChip: document.getElementById("rdMotionStatusChip"),
        inspectorBody: document.getElementById("rdMotionInspectorBody"),
        mapV2: document.getElementById("rdMotionMapV2"),
        playerPlayBtn: document.getElementById("rdmPlayBtn"),
        playerPrevBtn: document.getElementById("rdmPrevBtn"),
        playerNextBtn: document.getElementById("rdmNextBtn"),
        playerScrubber: document.getElementById("rdmScrubber"),
        playerClock: document.getElementById("rdmClock"),
        playerLiveBtn: document.getElementById("rdmLiveBtn"),
        motionSection: document.getElementById("agentMotionView"),
        theatreSection: document.getElementById("agentTheatreView"),
      };
    }

    function bind(el, type, fn, opts) {
      if (!el || typeof el.addEventListener !== "function") return;
      el.addEventListener(type, fn, opts);
      state.listeners.push(() => {
        try { el.removeEventListener(type, fn, opts); } catch (_) {}
      });
    }

    function setMapMode(mode) {
      const next = mode === "classic" ? "classic" : "orbital";
      state.mapMode = next;
      try { localStorage.setItem("rdm.mapMode", next); } catch (_) {}
      const els = getEls();
      if (els.root) els.root.dataset.mapMode = next;
      if (els.motionSection) els.motionSection.hidden = !(state.centerPane === "map" && next === "classic");
      if (state.centerPane === "map" && els.mapV2 && state.lastFrame) {
        renderOrchestrationMapV2(els.mapV2, state.lastFrame, buildRenderHandlers());
      }
      if (typeof options.onMapModeChange === "function") {
        options.onMapModeChange(next, state.centerPane, state.lastFrame);
      }
    }

    function makeIdleFrame() {
      return {
        runId: null,
        status: "idle",
        question: "Phiên nghiên cứu",
        roles: {},
        events: [],
        evidence: [],
        handoffs: [],
        runningTasks: [],
        queuedTasks: [],
        allEventCount: 0,
        stepCount: 0,
        playhead: 0,
        liveHead: 0,
        stepIndex: 0,
        isLive: false,
        isTerminal: false,
        selection: {},
      };
    }

    function setCenterPane(pane) {
      const next = pane === "map" ? "map" : (pane === "report" ? "report" : "pdf");
      state.centerPane = next;
      const els = getEls();
      if (els.root) {
        els.root.dataset.centerPane = next;
        els.root.dataset.mapMode = state.mapMode;
      }
      if (els.root && typeof els.root.querySelectorAll === "function") {
        els.root.querySelectorAll("[data-rdm-pane]").forEach((btn) => {
          const active = btn.dataset.rdmPane === next;
          btn.classList.toggle("active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
      }
      if (els.motionSection) els.motionSection.hidden = !(next === "map" && state.mapMode === "classic");
      if (els.mapV2) els.mapV2.hidden = next !== "map";
      if (els.theatreSection) els.theatreSection.hidden = next !== "pdf";
      const report = document.getElementById("rdmReport");
      if (report) report.hidden = next !== "report";
      if (next !== "pdf") setExpanded(false);
      setMobileCol("center");
      if (next !== "report") {
        stopWriterTypewriter(true);
      } else {
        stopDockTypewriter(false);
      }
      if (next === "map" && els.mapV2) {
        renderOrchestrationMapV2(els.mapV2, state.lastFrame || makeIdleFrame(), buildRenderHandlers());
      }
      if (next === "report" && state.lastFrame) {
        renderReport(state.lastFrame);
      }
      if (state.lastFrame) {
        syncWriterDock(state.lastFrame);
      }
      onSwitchPane(next, state.mapMode);
    }

    function setInspectorTab(tab) {
      const next = tab === "evidence" ? "evidence" : (tab === "detail" ? "detail" : "activity");
      if (next !== state.inspectorTab) {
        getEls().inspectorBody?.replaceChildren?.();
        const scrollHost = document.getElementById("rdMotionInspectorScroll");
        if (scrollHost) scrollHost.scrollTop = 0;
        if (next === "activity") state.activityPinnedBottom = true;
      }
      state.inspectorTab = next;
      const els = getEls();
      if (els.root && typeof els.root.querySelectorAll === "function") {
        els.root.querySelectorAll("[data-rdm-insp]").forEach((btn) => {
          const active = btn.dataset.rdmInsp === next;
          btn.classList.toggle("active", active);
          btn.setAttribute("aria-selected", active ? "true" : "false");
        });
      }
      if (next !== "activity") {
        stopDockTypewriter(true);
        const dock = document.getElementById("rdmWriterLiveDock");
        if (dock) dock.hidden = true;
      }
      if (state.lastFrame) {
        renderInspector(state.lastFrame);
        syncWriterDock(state.lastFrame);
      }
    }

    function setMobileCol(col) {
      const next = col === "rail" ? "rail" : (col === "inspector" ? "inspector" : "center");
      state.mobileCol = next;
      const els = getEls();
      if (els.root) els.root.dataset.mobileCol = next;
      if (els.root && typeof els.root.querySelectorAll === "function") {
        els.root.querySelectorAll("[data-rdm-mobile-col]").forEach((btn) => {
          btn.classList.toggle("active", btn.dataset.rdmMobileCol === next);
        });
      }
    }

    function buildRenderHandlers() {
      return {
        getMountedDocId,
        getScrollHost: () => document.getElementById("rdMotionInspectorScroll"),
        isPinnedBottom: () => Boolean(state.activityPinnedBottom),
        unlocatedKeys: state.unlocatedKeys,
        mapMode: state.mapMode,
        onChangeMapMode: (mode) => setMapMode(mode),
        onSelectRole: (roleKey) => {
          if (!session) return;
          const cur = session.getFrame()?.selection || {};
          const nextRole = cur.role === roleKey ? null : roleKey;
          session.setSelection({ role: nextRole, filterRole: nextRole });
          if (state.inspectorTab === "detail") setInspectorTab("activity");
          if (nextRole) setMobileCol("inspector");
        },
        onSeekStep: (stepIdx) => {
          options.onUserPlaybackAction?.("seek");
          if (playback && typeof playback.seek === "function") {
            playback.seek(stepIdx);
          } else if (session) {
            session.setPlayhead(stepIdx, { followLive: false });
          }
        },
        onJumpToEvidence: (item) => {
          onJumpToEvidence(item);
        },
      };
    }

    function renderInspector(frame) {
      const els = getEls();
      if (!els.inspectorBody) return;
      const handlers = buildRenderHandlers();
      const role = frame.selection?.filterRole;
      const filter = document.getElementById("rdmFilter");
      if (filter) {
        filter.hidden = !role && state.inspectorTab !== "detail";
        document.getElementById("rdmFilterClear").textContent = role ? getArt().roleTheme(role).label + " ×" : "Tất cả Agent";
        document.getElementById("rdmAgentDetails").hidden = state.inspectorTab === "detail";
      }
      const body = els.inspectorBody;
      if (body.dataset && (body.dataset.tab !== state.inspectorTab || body.dataset.run !== String(frame.runId) ||
          body.querySelector?.(":scope > .rdm-detail-box:not(.rdm-trunc-notice)"))) {
        if (body.dataset.run !== String(frame.runId)) {
          state.activityPinnedBottom = true;
        }
        body.innerHTML = "";
        body.dataset.tab = state.inspectorTab;
        body.dataset.run = String(frame.runId);
        body.scrollTop = 0;
        const scrollHost = document.getElementById("rdMotionInspectorScroll");
        if (scrollHost && state.inspectorTab !== "activity") scrollHost.scrollTop = 0;
      }
      if (state.inspectorTab === "evidence") {
        renderEvidence(els.inspectorBody, frame, handlers);
      } else if (state.inspectorTab === "detail") {
        renderAgentDetail(els.inspectorBody, frame, handlers);
      } else {
        renderActivity(els.inspectorBody, frame, handlers);
      }
    }

    function formatSyncedClock(frame, pbState, idx, total) {
      if (pbState && pbState.clockLabel && pbState.playhead === idx && total > 0) {
        return pbState.clockLabel;
      }
      const fmt = globalScope.ResearchDeskMotionPlayback?.formatPlaybackClock;
      if (typeof fmt === "function" && Array.isArray(frame?.events) && frame.events.length > 0) {
        return fmt(frame.events, idx);
      }
      return pbState?.clockLabel || (total > 0 ? `Bước ${Math.min(total, idx + 1)}/${total}` : "Chưa có bước");
    }

    function updateRailFooter(frame, pbState = null) {
      if (!frame) return;
      const parallelFooter = document.getElementById("rdMotionParallelFooter");
      const footerIcon = document.getElementById("rdMotionFooterIcon");
      const badge = document.getElementById("rdMotionConcurrencyBadge");
      if (!badge) return;

      const art = getArt();
      const summary = computeRailFooterSummary(frame, pbState);
      const iconHtml = summary.iconKind === "dot"
        ? '<span class="rdm-footer-live-dot" aria-hidden="true"></span>'
        : art.renderIcon(summary.iconKind, summary.iconKind === "pause" ? 16 : 18);

      badge.textContent = summary.text;
      badge.title = summary.title || summary.text;
      badge.hidden = false;
      if (footerIcon && footerIcon.dataset?.stateKey !== `${summary.stateClass}:${summary.iconKind}`) {
        if (footerIcon.dataset) footerIcon.dataset.stateKey = `${summary.stateClass}:${summary.iconKind}`;
        footerIcon.innerHTML = iconHtml;
      }
      if (parallelFooter) {
        parallelFooter.className = `rdm-rail-footer ${summary.stateClass}`;
        parallelFooter.title = summary.title || summary.text;
      }
    }

    function syncTopNavBadges(frame) {
      const totalSteps = Math.max(0, Number(frame?.allEventCount ?? frame?.stepCount ?? 0));
      const curStepNum = totalSteps > 0 ? Math.min(totalSteps, Math.max(1, Number(frame?.playhead ?? frame?.stepIndex ?? 0) + 1)) : 0;
      const isLive = Boolean(frame?.isLive);
      const hasRun = Boolean(!isLive && totalSteps > 0);
      const labelText = totalSteps > 0 ? (isLive ? `Live • ${curStepNum}/${totalSteps}` : `${curStepNum}/${totalSteps}`) : "";
      for (const dotId of ["rdmNavLiveDot", "motionNavLiveDot"]) {
        const dot = document.getElementById(dotId);
        if (dot) {
          dot.classList.toggle("is-live", isLive);
          dot.classList.toggle("has-run", hasRun);
        }
      }
      for (const badgeId of ["rdmNavStepBadge", "motionNavStepBadge"]) {
        const b = document.getElementById(badgeId);
        if (b) {
          if (totalSteps > 0) {
            b.textContent = labelText;
            b.classList.add("visible");
          } else {
            b.textContent = "";
            b.classList.remove("visible");
          }
        }
      }
    }

    function stopLiveClockTimer() {
      if (state.liveClockTimer !== null) {
        try { clearInterval(state.liveClockTimer); } catch (_) {}
        state.liveClockTimer = null;
      }
    }

    function resolveLiveStartMs(frame) {
      const parse = globalScope.ResearchDeskMotionPlayback?.parseReliableEpochMs;
      const firstEvMs = typeof parse === "function" ? parse(frame?.events?.[0]) : null;
      const nowMs = Date.now();
      if (Number.isFinite(firstEvMs) && firstEvMs > 0 && firstEvMs <= nowMs + 10000) {
        return firstEvMs;
      }
      if (state.liveWallStartMs > 0) return state.liveWallStartMs;
      return nowMs;
    }

    function computeLiveClockDisplay(frame, pbState, idx, total) {
      const pbClock = formatSyncedClock(frame, pbState, idx, total);
      if (frame?.isLive && frame?.runId && state.mounted) {
        const startMs = resolveLiveStartMs(frame);
        const liveElapsedSec = Math.max(0, (Date.now() - startMs) / 1000);
        const parse = globalScope.ResearchDeskMotionPlayback?.parseReliableEpochMs;
        const tEnd = typeof parse === "function" && total > 0 ? parse(frame?.events?.[total - 1]) : null;
        const maxEventSec = (Number.isFinite(tEnd) && tEnd >= startMs) ? (tEnd - startMs) / 1000 : 0;
        const totalSec = Math.max(liveElapsedSec, maxEventSec);
        let curSec = totalSec;
        if (!frame.isFollowingLive && typeof parse === "function" && total > 0) {
          const tCur = parse(frame?.events?.[Math.min(total - 1, Math.max(0, idx))]);
          if (Number.isFinite(tCur) && tCur >= startMs) {
            curSec = Math.min(totalSec, (tCur - startMs) / 1000);
          }
        }
        const stepPrefix = total > 0 ? `Bước ${Math.min(total, idx + 1)}/${total} · ` : "";
        return {
          text: `${mmss(curSec)} / ${mmss(totalSec)}`,
          title: `${stepPrefix}${curSec.toFixed(1)}s / ${totalSec.toFixed(1)}s`,
          liveSec: totalSec,
        };
      }
      const time = pbClock.match(/([\d.]+)s \/ ([\d.]+)s/);
      return {
        text: time ? mmss(+time[1]) + " / " + mmss(+time[2]) : pbClock,
        title: pbClock,
        liveSec: null,
      };
    }

    function tickLiveClockDom() {
      if (!state.mounted || !state.lastFrame || !state.lastFrame.isLive || !state.lastFrame.runId) {
        stopLiveClockTimer();
        return;
      }
      const frame = state.lastFrame;
      const els = getEls();
      const total = Math.max(0, Number(frame?.allEventCount ?? frame?.stepCount ?? 0));
      const idx = Math.max(0, Number(frame?.playhead ?? frame?.stepIndex ?? 0));
      const pbState = playback && typeof playback.getState === "function" ? playback.getState() : null;
      const clk = computeLiveClockDisplay(frame, pbState, idx, total);
      if (els.playerClock) {
        els.playerClock.textContent = clk.text;
        els.playerClock.title = clk.title;
      }
      if (els.statusChip && !frame.awaitingFinalMotion && !frame.hasHistoryGap && clk.liveSec !== null) {
        els.statusChip.textContent = `Đang chạy • ${mmss(clk.liveSec)}`;
      }
      if (frame.isFollowingLive && clk.liveSec !== null && els.inspectorBody && typeof els.inspectorBody.querySelector === "function") {
        const curSeq = els.inspectorBody.querySelector(".rdm-activity-row.is-current .rdm-act-seq");
        if (curSeq) curSeq.textContent = mmss(clk.liveSec);
      }
    }

    function syncLiveClockTimer(frame) {
      if (!state.mounted || !frame || !frame.isLive || !frame.runId || typeof setInterval !== "function") {
        stopLiveClockTimer();
        return;
      }
      const runKey = String(frame.runId);
      if (state.liveWallRunId !== runKey) {
        state.liveWallRunId = runKey;
        state.liveWallStartMs = Date.now();
      }
      if (state.liveClockTimer === null) {
        const t = setInterval(tickLiveClockDom, 250);
        if (t && typeof t.unref === "function") t.unref();
        state.liveClockTimer = t;
      }
    }

    function renderPlayer(frame, pbState = null) {
      const els = getEls();
      const total = Math.max(0, Number(frame?.allEventCount ?? frame?.stepCount ?? 0));
      const idx = Math.max(0, Number(frame?.playhead ?? frame?.stepIndex ?? 0));
      if (els.playerScrubber) {
        els.playerScrubber.max = String(Math.max(0, total - 1));
        els.playerScrubber.value = String(total > 0 ? Math.min(total - 1, idx) : 0);
        els.playerScrubber.disabled = total <= 1;
        const at = idx / Math.max(1, total - 1);
        els.playerScrubber.style.setProperty("--progress", (100 * at) + "%");
        els.playerScrubber.style.setProperty("--spacing", total > 1 && total <= 40 ? 100 / (total - 1) + "%" : "0px");
        els.playerPrevBtn.disabled = idx <= 0;
        els.playerNextBtn.disabled = idx >= total - 1;
      }
      if (els.playerClock) {
        const clk = computeLiveClockDisplay(frame, pbState, idx, total);
        els.playerClock.textContent = clk.text;
        els.playerClock.title = clk.title;
      }
      if (els.playerPlayBtn) {
        const playing = Boolean(pbState?.isPlaying || (frame.isLive && frame.isFollowingLive));
        els.playerPlayBtn.disabled = total < 2 && !frame.isLive;
        els.root.classList.toggle("rdm-paused", !playing);
        els.playerPlayBtn.setAttribute("aria-label", playing ? "Tạm dừng" : "Phát lại");
        els.playerPlayBtn.innerHTML = getArt().renderIcon(playing ? "pause" : "play", 23);
      }
      if (els.playerLiveBtn) {
        const isLive = Boolean(frame?.isFollowingLive && frame?.isLive);
        els.playerLiveBtn.hidden = !frame.isLive;
        els.playerLiveBtn.classList.toggle("is-live", isLive);
        els.playerLiveBtn.textContent = isLive ? "● Trực tiếp" : "Về trực tiếp";
      }
      updateRailFooter(frame, pbState);
    }

    function stopWriterTypewriter(finishFull = false) {
      if (!state.writerTypewriter) return;
      const tw = state.writerTypewriter;
      state.writerTypewriter = null;
      try {
        if (finishFull) tw.skip();
        else tw.destroy();
      } catch (_) {}
    }

    function collectWriterFigures(frame, report) {
      const seen = new Set();
      const out = [];
      const pushFig = (ref) => {
        if (!ref || typeof ref !== "object") return;
        const docId = String(ref.document_id || ref.catalog_id || "").trim();
        const figId = String(ref.figure_id || "").trim();
        const page = Number(ref.page);
        if (!docId || /[/\\]/.test(docId) || /^\.{1,2}$/.test(docId)) return;
        if (!/^[\w-]+$/.test(figId) || !Number.isSafeInteger(page) || page < 1) return;
        const key = `${docId}:${figId}`;
        if (seen.has(key)) return;
        seen.add(key);
        out.push({
          document_id: docId,
          figure_id: figId,
          page,
          caption: String(ref.caption || ref.label || ref.quote || "").trim(),
          label: String(ref.label || "").trim(),
          document_name: String(ref.document_name || ref.doc_name || "").trim(),
          document_sha256: String(ref.document_sha256 || "").trim(),
          bbox: ref.bbox || null,
          visual_bbox: ref.visual_bbox || null,
          figure_box: ref.figure_box || null,
        });
      };
      if (report?.available && Array.isArray(report.figures)) {
        report.figures.forEach(pushFig);
      }
      if (Array.isArray(frame?.evidence)) {
        frame.evidence.forEach(pushFig);
      }
      return out;
    }

    function syncWriterStudioControls({ typing = false, paused = false, hasReport = false, canAnimate = false, pct = 0, figDone = 0, figTotal = 0 } = {}) {
      const pauseBtn = document.getElementById("rdmWriterPauseBtn");
      const skipBtn = document.getElementById("rdmWriterSkipBtn");
      const replayBtn = document.getElementById("rdmWriterReplayBtn");
      const pctPill = document.getElementById("rdmReportProgressPill");
      const track = document.getElementById("rdmReportProgressTrack");
      const fill = document.getElementById("rdmReportProgressFill");
      const head = document.getElementById("rdmReportHead");
      if (head) head.classList.toggle("is-writing", typing && !paused);
      if (pauseBtn) {
        pauseBtn.hidden = !typing;
        pauseBtn.textContent = paused ? "Tiếp tục" : "Tạm dừng";
      }
      if (skipBtn) skipBtn.hidden = !typing;
      if (replayBtn) replayBtn.hidden = !(hasReport && canAnimate && !typing);
      if (pctPill) {
        pctPill.hidden = !typing;
        pctPill.textContent = figTotal > 0 ? `${pct}% · Ảnh ${figDone}/${figTotal}` : `${pct}%`;
      }
      if (track) track.hidden = !typing;
      if (fill) fill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    }

    function renderReport(frame, { forceReplay = false } = {}) {
      const el = document.getElementById("rdmReportBody");
      if (!el || !frame) return;
      const art = getArt();
      const avHost = document.getElementById("rdmReportWriterAv");
      if (avHost && !avHost.innerHTML) {
        avHost.innerHTML = art.renderAvatar("writer", "rpt_hdr", 34);
      }

      const report = frame.report;
      const done = Boolean(report?.available && report.text);
      const figs = collectWriterFigures(frame, report);
      const figCount = figs.length;
      const status = document.getElementById("rdmReportState");
      const runKey = String(frame.runId || "default");
      const createTw = typeof globalScope?.ResearchDeskMotion?.createDomTypewriter === "function"
        ? globalScope.ResearchDeskMotion.createDomTypewriter
        : null;
      const canAnimate = Boolean(
        createTw &&
        typeof requestAnimationFrame === "function" &&
        !isReducedMotionPreferred()
      );
      const isReportPaneVisible = state.centerPane === "report";
      const justArrivedLive = Boolean(done && state.waitingReportRunId && state.waitingReportRunId === runKey);
      const needsFirstVisitAnim = Boolean(done && isReportPaneVisible && canAnimate && !state.animatedReportRuns.has(runKey));
      const shouldAnimate = Boolean(done && isReportPaneVisible && canAnimate && (forceReplay || state.pendingWriterReplay || justArrivedLive || needsFirstVisitAnim));

      const writerRunning = frame.roles?.writer?.status === "running" || frame.currentEvent?.role === "writer";
      if (status) {
        if (shouldAnimate) {
          status.textContent = figCount > 0
            ? `Đang viết nổi từng chữ & trích xuất ${figCount} ảnh...`
            : "Đang viết nổi từng chữ...";
        } else if (done) {
          status.textContent = figCount > 0 ? `Đã hoàn tất · ${figCount} ảnh trích xuất` : "Đã có báo cáo";
        } else if (writerRunning) {
          status.textContent = "Đang tổng hợp & soạn thảo...";
        } else {
          status.textContent = frame.isTerminal ? "Đã kết thúc" : "Chờ Agent 5";
        }
      }

      const signature = JSON.stringify([
        frame.runId,
        frame.question,
        report,
        !done && frame.kpi,
        !done && figCount,
        !done && writerRunning,
        frame.isLive,
        frame.isTerminal,
        isReportPaneVisible && done && state.animatedReportRuns.has(runKey),
      ]);
      if (!forceReplay && !shouldAnimate && state.reportSignature === signature) return;
      state.reportSignature = signature;

      stopWriterTypewriter(false);
      state.writerManualScroll = false;

      const heading = `<h2 class="rdm-writer-doc-title">${esc(frame.question || "Báo cáo nghiên cứu")}</h2>`;
      if (done || (frame.isTerminal && report?.available)) {
        el.innerHTML = `<div class="rdm-writer-manuscript">${heading}${options.renderReport?.(report) ?? esc(report.text)}</div>`;
        const manuscriptEl = el.querySelector(".rdm-writer-manuscript") || el;
        if (typeof options.mountReportFigures === "function" && figCount > 0) {
          try { options.mountReportFigures(manuscriptEl, report, figs); } catch (_) {}
        }

        if (shouldAnimate) {
          state.pendingWriterReplay = false;
          state.waitingReportRunId = null;
          state.animatedReportRuns.add(runKey);
          const totalFigsInDom = manuscriptEl.querySelectorAll("figure.answer-figure, .answer-figure-card").length || figCount;
          let figDone = 0;
          let lastScrollTs = 0;
          syncWriterStudioControls({ typing: true, paused: false, hasReport: true, canAnimate: true, pct: 0, figDone: 0, figTotal: totalFigsInDom });
          el.scrollTop = 0;

          const tw = createTw(manuscriptEl, {
            charsPerSecond: 112,
            getSpeed: () => Number(playback?.getState?.()?.speed) || 1,
            onPercentProgress: (pct) => {
              syncWriterStudioControls({ typing: true, paused: tw.isPaused(), hasReport: true, canAnimate: true, pct, figDone, figTotal: totalFigsInDom });
            },
            onFigureRevealed: (figEl) => {
              figDone += 1;
              if (status) {
                const pg = figEl?.dataset?.page ? ` Trang ${figEl.dataset.page}` : "";
                status.textContent = `Đang trích xuất hình${pg} (${figDone}/${totalFigsInDom})...`;
              }
            },
            onProgress: (caretEl) => {
              if (state.writerManualScroll || !caretEl) return;
              const now = typeof performance !== "undefined" ? performance.now() : Date.now();
              if (now - lastScrollTs < 150) return;
              lastScrollTs = now;
              try {
                const cr = caretEl.getBoundingClientRect();
                const er = el.getBoundingClientRect();
                if (cr.bottom > er.bottom - 48) {
                  el.scrollTop += Math.min(130, cr.bottom - er.bottom + 84);
                }
              } catch (_) {}
            },
            onComplete: () => {
              if (state.writerTypewriter === tw) state.writerTypewriter = null;
              if (status) {
                status.textContent = totalFigsInDom > 0 ? `Đã hoàn tất · ${totalFigsInDom} ảnh trích xuất` : "Đã có báo cáo";
              }
              syncWriterStudioControls({ typing: false, paused: false, hasReport: true, canAnimate: true, pct: 100, figDone: totalFigsInDom, figTotal: totalFigsInDom });
            },
          });
          state.writerTypewriter = tw;
          tw.start();
          return;
        }

        if (isReportPaneVisible) {
          state.animatedReportRuns.add(runKey);
        }
        state.waitingReportRunId = null;
        syncWriterStudioControls({ typing: false, paused: false, hasReport: true, canAnimate, pct: 100, figDone: figCount, figTotal: figCount });
        el.scrollTop = 0;
        return;
      }

      // Pre-Writer Live Standby & Live Extracted Figures Preview
      state.waitingReportRunId = runKey;
      syncWriterStudioControls({ typing: false, paused: false, hasReport: false, canAnimate: false });

      const activeRoleKey = (frame.activeRoles || [])[0] || frame.currentEvent?.role || "supervisor";
      const activeTheme = art.roleTheme(activeRoleKey);
      const stageHeadline = writerRunning
        ? "Agent 5 • Writer đang tổng hợp bằng chứng, căn chỉnh trích dẫn & soạn báo cáo..."
        : (frame.isTerminal
          ? "Phiên này chưa có báo cáo xuất bản."
          : `${activeTheme.label} đang xử lý — Agent 5 • Writer sẽ viết nổi từng chữ ngay khi nhận đủ bằng chứng đã kiểm chứng.`);

      const liveShimmer = writerRunning ? `
        <div class="rdm-writer-draft-shimmer" aria-hidden="true">
          <span style="width:94%"></span>
          <span style="width:82%"></span>
          <span style="width:88%"></span>
          <span style="width:64%"></span>
        </div>
      ` : "";

      const figsPreviewHtml = figCount > 0 ? `
        <div class="rdm-writer-live-figs">
          <div class="rdm-writer-live-figs-head">
            <span>Hình ảnh gốc đã trích xuất cho Agent 5 (${figCount})</span>
            <small>Nhấn vào ảnh để đóng khung trên PDF</small>
          </div>
          <div class="rdm-writer-live-figs-grid">
            ${figs.map((f, idx) => {
              const src = `/api/documents/${encodeURIComponent(f.document_id)}/figures/${encodeURIComponent(f.figure_id)}`;
              const cap = trunc(f.caption || f.label || `Hình trích xuất Trang ${f.page}`, 92);
              return `
                <button type="button" class="rdm-writer-fig-preview" data-writer-fig-idx="${idx}" title="Mở hình trên PDF · Trang ${f.page}">
                  <span class="rdm-writer-fig-badge">Trang ${f.page}</span>
                  <img src="${esc(src)}" alt="${esc(cap)}" loading="lazy">
                  <span class="rdm-writer-fig-cap">${esc(cap)}</span>
                </button>
              `;
            }).join("")}
          </div>
        </div>
      ` : "";

      el.innerHTML = `
        <div class="rdm-writer-standby${writerRunning ? " is-drafting" : ""}">
          ${heading}
          <p class="rdm-writer-standby-lead">${esc(stageHeadline)}</p>
          ${liveShimmer}
          <div class="rdm-progress">
            ${art.renderIcon("evidence", 20)}
            <span>${frame.evidence?.length || 0} bằng chứng · ${frame.kpi?.verifiedCount || 0} đã kiểm chứng NLI${figCount > 0 ? ` · ${figCount} ảnh Figure` : ""}</span>
          </div>
          ${figsPreviewHtml}
        </div>
      `;

      el.querySelectorAll("[data-writer-fig-idx]").forEach((btn) => {
        btn.onclick = () => {
          const idx = parseInt(btn.dataset.writerFigIdx || "-1", 10);
          const f = figs[idx];
          if (f) onJumpToEvidence({ ...f, catalog_id: f.document_id, unit_type: "figure", origin_role: "reader" });
        };
      });

      if (!frame.isLive && frame.canSeekReport && frame.playhead < frame.liveHead) {
        const seek = document.createElement("button");
        seek.type = "button";
        seek.className = "rdm-writer-seek-btn";
        seek.innerHTML = art.renderIcon("skipforward", 16) + "Tua đến Agent 5 viết báo cáo";
        seek.onclick = () => {
          state.pendingWriterReplay = true;
          playback?.seek(frame.liveHead);
        };
        const host = el.querySelector(".rdm-writer-standby") || el;
        host.appendChild(seek);
      }
      el.scrollTop = 0;
    }

    function replayWriterStudio() {
      if (!state.mounted) return;
      setCenterPane("report");
      const frame = state.lastFrame || (session && typeof session.getFrame === "function" ? session.getFrame() : null);
      if (!frame) return;
      if (!frame.report?.available && frame.canSeekReport && frame.playhead < frame.liveHead) {
        state.pendingWriterReplay = true;
        playback?.seek(frame.liveHead);
        return;
      }
      renderReport(frame, { forceReplay: true });
    }

    function stopDockTypewriter(finishFull = false) {
      if (!state.dockTypewriter) return;
      const tw = state.dockTypewriter;
      state.dockTypewriter = null;
      try {
        if (finishFull) tw.skip();
        else tw.destroy();
      } catch (_) {}
    }

    function syncWriterDockControls({ typing = false, paused = false, hasReport = false, canAnimate = false, pct = 0, figDone = 0, figTotal = 0 } = {}) {
      const pauseBtn = document.getElementById("rdmWriterDockPauseBtn");
      const skipBtn = document.getElementById("rdmWriterDockSkipBtn");
      const replayBtn = document.getElementById("rdmWriterDockReplayBtn");
      const pctPill = document.getElementById("rdmWriterDockPct");
      const track = document.getElementById("rdmWriterDockTrack");
      const fill = document.getElementById("rdmWriterDockFill");
      const head = document.getElementById("rdmWriterDockHead");
      if (head) head.classList.toggle("is-writing", typing && !paused);
      if (pauseBtn) {
        pauseBtn.hidden = !typing;
        pauseBtn.textContent = paused ? "Tiếp tục" : "Tạm dừng";
      }
      if (skipBtn) skipBtn.hidden = !typing;
      if (replayBtn) replayBtn.hidden = !(hasReport && canAnimate && !typing);
      if (pctPill) {
        pctPill.hidden = !typing;
        pctPill.textContent = figTotal > 0 ? `${pct}% · Ảnh ${figDone}/${figTotal}` : `${pct}%`;
      }
      if (track) track.hidden = !typing;
      if (fill) fill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    }

    function setDockCollapsed(collapsed) {
      state.dockCollapsed = Boolean(collapsed);
      const dock = document.getElementById("rdmWriterLiveDock");
      const toggleBtn = document.getElementById("rdmWriterDockToggleBtn");
      if (dock) dock.classList.toggle("is-collapsed", state.dockCollapsed);
      if (toggleBtn) {
        toggleBtn.textContent = state.dockCollapsed ? "Mở" : "Thu gọn";
        toggleBtn.setAttribute("aria-expanded", String(!state.dockCollapsed));
      }
    }

    function syncWriterDock(frame, { forceReplay = false } = {}) {
      const dock = document.getElementById("rdmWriterLiveDock");
      const body = document.getElementById("rdmWriterDockBody");
      const status = document.getElementById("rdmWriterDockState");
      if (!dock || !body) return;

      if (!frame || !frame.runId) {
        stopDockTypewriter(false);
        dock.hidden = true;
        return;
      }

      const runKey = String(frame.runId || "default");
      if (state.dockRunId !== runKey) {
        state.dockRunId = runKey;
        state.dockCollapsed = false;
        state.dockSignature = null;
      }

      const report = frame.report;
      const hasReport = Boolean(report?.available && report.text);
      const figs = collectWriterFigures(frame, report);
      const figCount = figs.length;
      const writerActive = Boolean(frame.roles?.writer?.status === "running" || frame.currentEvent?.role === "writer");
      const justArrivedLive = Boolean(hasReport && state.dockWaitingRunId === runKey);
      const filterRole = frame.selection?.filterRole || null;

      // Live inside Hoạt động tab when on Sơ đồ Agent or Diễn hoạt PDF, right when Agent 5 starts or finishes
      const showInActivity = Boolean(
        state.inspectorTab === "activity" &&
        state.centerPane !== "report" &&
        (!filterRole || filterRole === "writer") &&
        (writerActive || hasReport)
      );

      state.dockWaitingRunId = hasReport ? null : runKey;

      if (!showInActivity) {
        stopDockTypewriter(false);
        dock.hidden = true;
        return;
      }

      const scrollActivityToBottom = () => {
        const scrollHost = document.getElementById("rdMotionInspectorScroll");
        if (!scrollHost || typeof scrollHost.scrollHeight !== "number") return;
        scrollHost.scrollTop = scrollHost.scrollHeight;
        if (typeof requestAnimationFrame === "function") {
          requestAnimationFrame(() => {
            if (state.mounted && state.inspectorTab === "activity" && state.activityPinnedBottom) {
              scrollHost.scrollTop = scrollHost.scrollHeight;
            }
          });
        }
      };

      const wasHidden = dock.hidden;
      dock.hidden = false;
      const shouldBringIntoView = Boolean(forceReplay || justArrivedLive || (wasHidden && state.activityPinnedBottom));
      if (forceReplay || justArrivedLive || wasHidden) {
        setDockCollapsed(false);
      } else {
        setDockCollapsed(state.dockCollapsed);
      }
      if (shouldBringIntoView) {
        state.activityPinnedBottom = true;
        scrollActivityToBottom();
      }

      const art = getArt();
      const avHost = document.getElementById("rdmWriterDockAv");
      if (avHost && !avHost.innerHTML) {
        avHost.innerHTML = art.renderAvatar("writer", "dock_hdr", 28);
      }

      const createTw = typeof globalScope?.ResearchDeskMotion?.createDomTypewriter === "function"
        ? globalScope.ResearchDeskMotion.createDomTypewriter
        : null;
      const canAnimate = Boolean(
        createTw &&
        typeof requestAnimationFrame === "function" &&
        !isReducedMotionPreferred()
      );
      const shouldAnimate = Boolean(
        hasReport &&
        canAnimate &&
        (forceReplay || justArrivedLive || !state.dockAnimatedRuns.has(runKey))
      );

      const sig = JSON.stringify([
        runKey,
        hasReport,
        hasReport ? report.text?.length : 0,
        figCount,
        writerActive,
        Boolean(state.dockAnimatedRuns.has(runKey)),
      ]);
      if (!forceReplay && !shouldAnimate && state.dockSignature === sig) return;
      state.dockSignature = sig;

      stopDockTypewriter(false);
      state.dockManualScroll = false;

      if (!hasReport) {
        if (status) {
          status.textContent = figCount > 0
            ? `Đang tổng hợp & viết (${figCount} ảnh)...`
            : "Đang tổng hợp & soạn thảo...";
        }
        syncWriterDockControls({ typing: false, paused: false, hasReport: false, canAnimate: false });
        const figsPreviewHtml = figCount > 0 ? `
          <div class="rdm-writer-live-figs">
            <div class="rdm-writer-live-figs-head">
              <span>Ảnh gốc trích xuất (${figCount})</span>
              <small>Nhấn để mở trên PDF</small>
            </div>
            <div class="rdm-writer-live-figs-grid">
              ${figs.map((f, idx) => {
                const src = `/api/documents/${encodeURIComponent(f.document_id)}/figures/${encodeURIComponent(f.figure_id)}`;
                const cap = trunc(f.caption || f.label || `Hình trích xuất Trang ${f.page}`, 68);
                return `
                  <button type="button" class="rdm-writer-fig-preview" data-dock-fig-idx="${idx}" title="Mở hình trên PDF · Trang ${f.page}">
                    <span class="rdm-writer-fig-badge">Trang ${f.page}</span>
                    <img src="${esc(src)}" alt="${esc(cap)}" loading="lazy">
                    <span class="rdm-writer-fig-cap">${esc(cap)}</span>
                  </button>
                `;
              }).join("")}
            </div>
          </div>
        ` : "";
        body.innerHTML = `
          <div class="rdm-writer-draft-shimmer" aria-hidden="true">
            <span style="width:92%"></span>
            <span style="width:76%"></span>
            <span style="width:85%"></span>
          </div>
          ${figsPreviewHtml}
        `;
        body.querySelectorAll("[data-dock-fig-idx]").forEach((btn) => {
          btn.onclick = () => {
            const idx = parseInt(btn.dataset.dockFigIdx || "-1", 10);
            const f = figs[idx];
            if (f) onJumpToEvidence({ ...f, catalog_id: f.document_id, unit_type: "figure", origin_role: "reader" });
          };
        });
        body.scrollTop = 0;
        return;
      }

      // Report available -> render luminous manuscript + real extracted PDF figures right inside Hoạt động!
      body.innerHTML = `<div class="rdm-writer-manuscript rdm-writer-dock-manuscript">${options.renderReport?.(report) ?? esc(report.text)}</div>`;
      const manuscriptEl = body.querySelector(".rdm-writer-manuscript") || body;
      if (typeof options.mountReportFigures === "function" && figCount > 0) {
        try { options.mountReportFigures(manuscriptEl, report, figs); } catch (_) {}
      }

      if (shouldAnimate) {
        state.dockAnimatedRuns.add(runKey);
        const totalFigsInDom = manuscriptEl.querySelectorAll("figure.answer-figure, .answer-figure-card").length || figCount;
        let figDone = 0;
        let lastScrollTs = 0;
        if (status) {
          status.textContent = totalFigsInDom > 0
            ? `Đang viết nổi từng chữ & trích xuất ${totalFigsInDom} ảnh...`
            : "Đang viết nổi từng chữ...";
        }
        syncWriterDockControls({ typing: true, paused: false, hasReport: true, canAnimate: true, pct: 0, figDone: 0, figTotal: totalFigsInDom });
        body.scrollTop = 0;

        const tw = createTw(manuscriptEl, {
          charsPerSecond: 118,
          getSpeed: () => Number(playback?.getState?.()?.speed) || 1,
          onPercentProgress: (pct) => {
            syncWriterDockControls({ typing: true, paused: tw.isPaused(), hasReport: true, canAnimate: true, pct, figDone, figTotal: totalFigsInDom });
          },
          onFigureRevealed: (figEl) => {
            figDone += 1;
            if (status) {
              const pg = figEl?.dataset?.page ? ` Trang ${figEl.dataset.page}` : "";
              status.textContent = `Đang trích xuất hình${pg} (${figDone}/${totalFigsInDom})...`;
            }
          },
          onProgress: (caretEl) => {
            if (state.dockManualScroll || !caretEl || state.dockCollapsed) return;
            const now = typeof performance !== "undefined" ? performance.now() : Date.now();
            if (now - lastScrollTs < 150) return;
            lastScrollTs = now;
            try {
              const cr = caretEl.getBoundingClientRect();
              const br = body.getBoundingClientRect();
              if (cr.bottom > br.bottom - 28) {
                body.scrollTop += Math.min(100, cr.bottom - br.bottom + 54);
              }
            } catch (_) {}
          },
          onComplete: () => {
            if (state.dockTypewriter === tw) state.dockTypewriter = null;
            if (status) {
              status.textContent = totalFigsInDom > 0 ? `Đã hoàn tất · ${totalFigsInDom} ảnh trích xuất` : "Đã hoàn tất báo cáo";
            }
            syncWriterDockControls({ typing: false, paused: false, hasReport: true, canAnimate: true, pct: 100, figDone: totalFigsInDom, figTotal: totalFigsInDom });
          },
        });
        state.dockTypewriter = tw;
        tw.start();
        return;
      }

      if (status) {
        status.textContent = figCount > 0 ? `Đã hoàn tất · ${figCount} ảnh trích xuất` : "Đã hoàn tất báo cáo";
      }
      syncWriterDockControls({ typing: false, paused: false, hasReport: true, canAnimate, pct: 100, figDone: figCount, figTotal: figCount });
      body.scrollTop = 0;
    }

    function setExpanded(value) {
      getEls().root?.classList.toggle("rdm-expanded", value);
      document.getElementById("rdmExpandPdf")?.setAttribute("aria-pressed", String(value));
    }

    function setSessionRuns(runs = [], activeRunId = null) {
      const sel = document.getElementById("rdmRunSelect");
      if (!sel) return;
      const list = Array.isArray(runs) ? runs.filter(r => r && r.id) : [];
      if (list.length <= 1) {
        sel.hidden = true;
        sel.innerHTML = "";
        return;
      }
      sel.hidden = false;
      sel.innerHTML = list.map((r, i) => {
        const q = trunc(r.question || `Lượt ${i + 1}`, 22);
        return `<option value="${esc(r.id)}">Lượt ${i + 1}/${list.length} · ${esc(q)}</option>`;
      }).join("");
      const targetId = activeRunId ? String(activeRunId) : String(list[list.length - 1].id);
      if (list.some(r => String(r.id) === targetId)) {
        sel.value = targetId;
      }
    }

    function renderFrame(frame) {
      state.lastFrame = frame;
      syncTopNavBadges(frame);
      if (!state.mounted || !frame) return;
      const els = getEls();
      const handlers = buildRenderHandlers();

      const title = document.getElementById("rdmQuestion");
      if (title) title.textContent = title.title = frame.question || "Phiên nghiên cứu";
      const runSelect = document.getElementById("rdmRunSelect");
      if (runSelect && !runSelect.hidden && frame.runId) {
        const rid = String(frame.runId);
        if (Array.from(runSelect.options || []).some(o => o.value === rid)) {
          runSelect.value = rid;
        }
      }
      const count = document.getElementById("rdmEvidenceCount");
      if (count) count.textContent = String(frame.evidence?.length || 0);
      renderReport(frame);
      if (els.railList) renderAgentRail(els.railList, frame, handlers);
      const handoffOverlay = document.getElementById("rdMotionHandoffOverlay");
      if (handoffOverlay) {
        if (state.centerPane === "pdf") renderHandoffOverlay(handoffOverlay, frame);
        else { handoffOverlay.hidden = true; handoffOverlay.innerHTML = ""; }
      }
      if (els.statusChip) {
        let chipText = !frame.runId ? "Sẵn sàng" : frame.isLive ? "Đang chạy" : "Phát lại";
        let chipCls = "rdm-status-chip";
        if (frame.awaitingFinalMotion) {
          chipText = "Đang đồng bộ lượt cuối...";
          chipCls += " is-warn";
        } else if (frame.hasHistoryGap) {
          chipText = "Thiếu một phần lịch sử";
          chipCls += " is-warn";
        } else if (frame.runId && frame.historyCoverage === "step_replay") {
          chipText = "Phát lại theo bước";
        } else if (frame.status === "completed") {
          chipText = frame.timelineIncomplete ? "Hoàn tất (thiếu sự kiện cuối)" : "Hoàn tất";
          chipCls += frame.timelineIncomplete ? " is-warn" : " is-done";
        } else if (frame.status === "failed" || frame.status === "cancelled") {
          chipText = frame.status === "cancelled" ? "Đã hủy" : "Lỗi";
          chipCls += " is-err";
        }
        els.statusChip.className = chipCls;
        els.statusChip.textContent = chipText;
      }

      if (state.centerPane === "map" && els.mapV2) {
        renderOrchestrationMapV2(els.mapV2, frame, handlers);
        if (state.mapMode === "classic" && typeof options.onSyncClassicMap === "function") {
          options.onSyncClassicMap(frame);
        }
      }
      renderInspector(frame);
      syncWriterDock(frame);
      syncLiveClockTimer(frame);
      renderPlayer(frame, playback && typeof playback.getState === "function" ? playback.getState() : null);
      if (frame.isLive && state.mounted) tickLiveClockDom();
    }

    function mount() {
      if (state.mounted) return true;
      const els = getEls();
      if (!els.root || !els.centerHost) return false;

      // Move existing sections into `#rdMotionCenterHost` ONCE without duplicating any IDs!
      for (const sec of [els.motionSection, els.theatreSection]) {
        if (sec && sec.parentNode && sec.parentNode !== els.centerHost) {
          state.originalParents.set(sec, { parent: sec.parentNode, nextSibling: sec.nextSibling });
          els.centerHost.appendChild(sec);
        }
      }

      state.mounted = true;
      els.root.dataset.centerPane = state.centerPane;
      els.root.dataset.mapMode = state.mapMode;
      els.root.dataset.mobileCol = state.mobileCol;

      // Bind V2 controls
      els.root.querySelectorAll("[data-rdm-pane]").forEach((btn) => {
        bind(btn, "click", () => setCenterPane(btn.dataset.rdmPane));
      });
      els.root.querySelectorAll("[data-rdm-insp]").forEach((btn) => {
        bind(btn, "click", () => setInspectorTab(btn.dataset.rdmInsp));
      });
      els.root.querySelectorAll("[data-rdm-mobile-col]").forEach((btn) => {
        bind(btn, "click", () => setMobileCol(btn.dataset.rdmMobileCol));
      });
      els.root.querySelectorAll("[data-rdm-back-research]").forEach((btn) => {
        bind(btn, "click", () => onRequestResearchView());
      });

      const byId = id => document.getElementById(id);
      for (const [button,key] of [["theatrePdfPrevBtn","prev"], ["theatrePdfNextBtn","next"]]) {
        const el = byId(button);
        if (el) {
          const old = el.innerHTML;
          el.innerHTML = getArt().renderIcon(key,18);
          state.listeners.push(() => { el.innerHTML = old; });
        }
      }
      els.root.querySelectorAll("[data-icon]").forEach(el => {
        const iconName = el.dataset.icon;
        const size = iconName === "question" ? 22 : (iconName === "down" ? 16 : 19);
        el.innerHTML = getArt().renderIcon(iconName, size);
      });
      bind(byId("rdmRunSelect"), "change", (ev) => {
        const nextRunId = ev?.target?.value || null;
        if (nextRunId && typeof options.onSelectRun === "function") {
          options.onSelectRun(nextRunId);
        }
      });
      bind(byId("rdmInfo"), "click", () => { setInspectorTab("detail"); setMobileCol("inspector"); });
      bind(byId("rdmAgentDetails"), "click", () => setInspectorTab("detail"));
      bind(byId("rdmFilterClear"), "click", () => {
        session?.setSelection({ role: null, filterRole: null });
        setInspectorTab("activity");
      });
      const menu = byId("rdmDisplay");
      bind(document, "click", ev => { if (menu?.open && !menu.contains(ev.target)) menu.open = false; });
      bind(document, "keydown", ev => {
        if (ev.key === "Escape") {
          if (menu?.open) menu.open = false;
          else setExpanded(false);
        }
      });
      els.root.querySelectorAll("[data-rdm-opt]").forEach(input => {
        const key = input.dataset.rdmOpt;
        input.checked = key === "reduced" ? isReducedMotionPreferred() : true;
        try {
          const saved = localStorage.getItem("rdm." + key);
          if (saved != null) input.checked = saved === "true";
        } catch (_) {}
        const refresh = () => { els.root.dataset[key] = String(input.checked); };
        refresh();
        bind(input, "change", () => {
          refresh();
          try { localStorage.setItem("rdm." + key, String(input.checked)); } catch (_) {}
        });
      });
      bind(byId("rdmWriterReplayBtn"), "click", () => {
        if (state.lastFrame) renderReport(state.lastFrame, { forceReplay: true });
      });
      bind(byId("rdmWriterPauseBtn"), "click", () => {
        const tw = state.writerTypewriter;
        if (!tw || tw.isDone()) return;
        const btn = byId("rdmWriterPauseBtn");
        const statusEl = byId("rdmReportState");
        const head = byId("rdmReportHead");
        if (tw.isPaused()) {
          tw.resume();
          if (btn) btn.textContent = "Tạm dừng";
          if (statusEl) statusEl.textContent = "Đang viết nổi từng chữ...";
          if (head) head.classList.add("is-writing");
        } else {
          tw.pause();
          if (btn) btn.textContent = "Tiếp tục";
          if (statusEl) statusEl.textContent = "Đã tạm dừng viết";
          if (head) head.classList.remove("is-writing");
        }
      });
      bind(byId("rdmWriterSkipBtn"), "click", () => {
        stopWriterTypewriter(true);
      });
      bind(byId("rdmReportBody"), "wheel", () => { state.writerManualScroll = true; }, { passive: true });
      bind(byId("rdmReportBody"), "pointerdown", () => { state.writerManualScroll = true; }, { passive: true });
      bind(byId("rdmWriterDockReplayBtn"), "click", () => {
        if (state.lastFrame) syncWriterDock(state.lastFrame, { forceReplay: true });
      });
      bind(byId("rdmWriterDockPauseBtn"), "click", () => {
        const tw = state.dockTypewriter;
        if (!tw || tw.isDone()) return;
        const btn = byId("rdmWriterDockPauseBtn");
        const statusEl = byId("rdmWriterDockState");
        const head = byId("rdmWriterDockHead");
        if (tw.isPaused()) {
          tw.resume();
          if (btn) btn.textContent = "Tạm dừng";
          if (statusEl) statusEl.textContent = "Đang viết nổi từng chữ...";
          if (head) head.classList.add("is-writing");
        } else {
          tw.pause();
          if (btn) btn.textContent = "Tiếp tục";
          if (statusEl) statusEl.textContent = "Đã tạm dừng viết";
          if (head) head.classList.remove("is-writing");
        }
      });
      bind(byId("rdmWriterDockSkipBtn"), "click", () => {
        stopDockTypewriter(true);
      });
      bind(byId("rdmWriterDockExpandBtn"), "click", () => {
        stopDockTypewriter(false);
        replayWriterStudio();
      });
      bind(byId("rdmWriterDockToggleBtn"), "click", () => {
        setDockCollapsed(!state.dockCollapsed);
      });
      bind(byId("rdmWriterDockBody"), "wheel", () => { state.dockManualScroll = true; }, { passive: true });
      bind(byId("rdmWriterDockBody"), "pointerdown", () => { state.dockManualScroll = true; }, { passive: true });
      const inspScroll = byId("rdMotionInspectorScroll");
      bind(inspScroll, "scroll", () => {
        if (state.inspectorTab !== "activity" || !inspScroll) return;
        const gap = Math.max(0, Number(inspScroll.scrollHeight || 0) - Number(inspScroll.scrollTop || 0) - Number(inspScroll.clientHeight || 0));
        state.activityPinnedBottom = gap <= 56;
      }, { passive: true });
      bind(byId("rdmExpandPdf"), "click", () => setExpanded(!els.root.classList.contains("rdm-expanded")));
      bind(byId("rdmFullScreen"), "click", async () => {
        try {
          if (document.fullscreenElement) await document.exitFullscreen();
          else await els.root.requestFullscreen();
        } catch (_) { els.root.classList.toggle("rdm-focus"); }
      });
      bind(byId("rdmSpeed"), "change", ev => playback?.setSpeed(Number(ev.target.value)));
      bind(byId("rdmResetBtn"), "click", () => {
        options.onUserPlaybackAction?.("reset");
        state.activityPinnedBottom = true;
        if (state.lastFrame?.runId) {
          state.dockAnimatedRuns.delete(String(state.lastFrame.runId));
        }
        playback?.seek(0);
      });
      bind(els.playerPlayBtn, "click", () => {
        if (!playback) return;
        const st = playback.getState();
        if (st.isPlaying || (state.lastFrame?.isLive && state.lastFrame?.isFollowingLive)) playback.pause();
        else {
          if (state.lastFrame?.runId && state.lastFrame.playhead >= state.lastFrame.liveHead) {
            state.dockAnimatedRuns.delete(String(state.lastFrame.runId));
          }
          state.activityPinnedBottom = true;
          options.onUserPlaybackAction?.("play");
          playback.resume();
        }
      });
      bind(els.playerPrevBtn, "click", () => {
        options.onUserPlaybackAction?.("prev");
        if (playback) playback.step(-1);
      });
      bind(els.playerNextBtn, "click", () => {
        options.onUserPlaybackAction?.("next");
        if (playback) playback.step(1);
      });
      bind(els.playerScrubber, "input", () => {
        options.onUserPlaybackAction?.("scrub");
        const val = parseInt(els.playerScrubber.value, 10) || 0;
        if (playback) playback.seek(val);
        else if (session) session.setPlayhead(val, { followLive: false });
      });
      bind(els.playerLiveBtn, "click", () => {
        options.onUserPlaybackAction?.("live");
        state.activityPinnedBottom = true;
        if (playback) playback.goLive();
        else if (session) session.goLive();
      });
      if (session && typeof session.subscribe === "function") {
        state.unsubscribeSession = session.subscribe((frame) => renderFrame(frame));
      }
      if (playback && typeof playback.subscribe === "function") {
        state.unsubscribePlayback = playback.subscribe((pbState) => {
          if (state.lastFrame) renderPlayer(state.lastFrame, pbState);
        });
      }

      if (typeof ResizeObserver !== "undefined" && els.mapV2) {
        state.resizeObserver = new ResizeObserver(() => {
          if (state.mounted && state.centerPane === "map" && state.lastFrame) {
            renderOrchestrationMapV2(els.mapV2, state.lastFrame, buildRenderHandlers());
          }
        });
        state.resizeObserver.observe(els.mapV2);
      }

      // The research view stays active until a pane is explicitly requested.
      setInspectorTab(state.inspectorTab);
      const curFrame = session && typeof session.getFrame === "function" ? session.getFrame() : null;
      renderFrame(curFrame || makeIdleFrame());
      return true;
    }

    function unmount() {
      if (!state.mounted) return;
      state.mounted = false;
      stopLiveClockTimer();
      stopWriterTypewriter(false);
      stopDockTypewriter(false);
      state.reportSignature = null;
      state.dockSignature = null;
      state.dockRunId = null;
      state.dockCollapsed = false;
      state.dockWaitingRunId = null;
      state.activityPinnedBottom = true;
      state.pendingWriterReplay = false;
      setExpanded(false);
      if (document.fullscreenElement === getEls().root) document.exitFullscreen().catch(() => {});
      const menu = document.getElementById("rdmDisplay");
      if (menu) menu.open = false;
      if (state.unsubscribeSession) {
        try { state.unsubscribeSession(); } catch (_) {}
        state.unsubscribeSession = null;
      }
      if (state.unsubscribePlayback) {
        try { state.unsubscribePlayback(); } catch (_) {}
        state.unsubscribePlayback = null;
      }
      if (state.resizeObserver) {
        try { state.resizeObserver.disconnect(); } catch (_) {}
        state.resizeObserver = null;
      }
      while (state.listeners.length > 0) {
        const off = state.listeners.pop();
        try { off(); } catch (_) {}
      }
      // Restore moved sections cleanly to original DOM parents (rollback safety!)
      state.originalParents.forEach((orig, sec) => {
        if (!sec || !orig || !orig.parent) return;
        sec.hidden = false;
        if (orig.nextSibling && orig.nextSibling.parentNode === orig.parent) {
          orig.parent.insertBefore(sec, orig.nextSibling);
        } else {
          orig.parent.appendChild(sec);
        }
      });
      state.originalParents.clear();
      // Remove any residual flying clones
      for (const clone of Array.from(activeFlyClones)) {
        if (clone && clone.parentNode) clone.remove();
        activeFlyClones.delete(clone);
      }
    }

    function markEvidenceUnlocated(key, unlocated = true) {
      if (!key) return;
      if (unlocated) state.unlocatedKeys.add(String(key));
      else state.unlocatedKeys.delete(String(key));
      if (state.mounted && state.inspectorTab === "evidence" && state.lastFrame) {
        renderInspector(state.lastFrame);
      }
    }

    return {
      mount,
      unmount,
      setCenterPane,
      setMapMode,
      setInspectorTab,
      setMobileCol,
      setSessionRuns,
      renderFrame,
      replayWriterStudio,
      markEvidenceUnlocated,
      isMounted: () => state.mounted,
      getState: () => ({
        mounted: state.mounted,
        centerPane: state.centerPane,
        mapMode: state.mapMode,
        inspectorTab: state.inspectorTab,
        mobileCol: state.mobileCol,
        listenerCount: state.listeners.length,
        hasResizeObserver: Boolean(state.resizeObserver),
      }),
    };
  }

  const exportsObj = {
    isReducedMotionPreferred,
    computeRailFooterSummary,
    renderAgentRail,
    renderActivity,
    renderEvidence,
    renderAgentDetail,
    renderHandoffCard,
    renderOrchestrationMapV2,
    animateEvidenceTransfer,
    createMotionWorkspaceController,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportsObj;
  }
  if (globalScope) {
    globalScope.ResearchDeskMotionWorkspace = exportsObj;
  }
})(typeof window !== "undefined" ? window : globalThis);
