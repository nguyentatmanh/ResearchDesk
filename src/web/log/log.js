document.addEventListener("DOMContentLoaded", () => {
  const logStream = document.getElementById("logStream");
  const sseStatusPill = document.getElementById("sseStatusPill");
  const sysMode = document.getElementById("sysMode");
  const sysKaggle = document.getElementById("sysKaggle");
  const errCountEl = document.getElementById("errCount");
  const warnCountEl = document.getElementById("warnCount");
  const lineCountEl = document.getElementById("lineCount");
  const levelFilterGroup = document.getElementById("levelFilterGroup");
  const componentFilter = document.getElementById("componentFilter");
  const searchInput = document.getElementById("searchInput");
  const pauseBtn = document.getElementById("pauseBtn");
  const autoScrollBtn = document.getElementById("autoScrollBtn");
  const clearLogsBtn = document.getElementById("clearLogsBtn");
  const copyAiCtxBtn = document.getElementById("copyAiCtxBtn");
  const refreshSnapBtn = document.getElementById("refreshSnapBtn");
  const runsPanel = document.getElementById("runsPanel");
  const sysSnapshotBox = document.getElementById("sysSnapshotBox");

  const MAX_DOM_LINES = 1500;
  const allEntries = [];
  let levelFilter = "ALL";
  let compFilter = "ALL";
  let keywordFilter = "";
  let isPaused = false;
  let autoScroll = true;
  let evtSource = null;

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatMsgHtml(msg) {
    return escapeHtml(msg).replace(/\b(run_[a-zA-Z0-9_-]+)\b/g, '<span class="run-tag" data-run="$1" title="Click để lọc theo run này">$1</span>');
  }

  function matchesFilter(entry) {
    if (levelFilter !== "ALL" && entry.level !== levelFilter) return false;
    if (compFilter !== "ALL" && entry.component !== compFilter) return false;
    if (keywordFilter) {
      const hay = `${entry.message} ${entry.exc_text || ""} ${entry.run_id || ""} ${entry.component}`.toLowerCase();
      if (!hay.includes(keywordFilter)) return false;
    }
    return true;
  }

  function createLogRow(entry) {
    const row = document.createElement("div");
    row.className = `log-row level-${entry.level}`;
    row.innerHTML = `
      <span class="log-ts">${escapeHtml(entry.ts)}</span>
      <span class="log-lvl ${escapeHtml(entry.level)}">${escapeHtml(entry.level)}</span>
      <span class="log-comp" title="${escapeHtml(entry.logger)}:${entry.line}">[${escapeHtml(entry.component)}]</span>
      <span class="log-msg">${formatMsgHtml(entry.message)}</span>
      ${entry.exc_text ? `<pre class="log-exc">${escapeHtml(entry.exc_text)}</pre>` : ""}
    `;
    return row;
  }

  function updateCounters() {
    let err = 0;
    let warn = 0;
    for (const e of allEntries) {
      if (e.level === "ERROR" || e.level === "CRITICAL") err++;
      else if (e.level === "WARNING") warn++;
    }
    errCountEl.textContent = String(err);
    warnCountEl.textContent = String(warn);
    lineCountEl.textContent = String(allEntries.length);
  }

  function rerenderStream() {
    const frag = document.createDocumentFragment();
    const filtered = allEntries.filter(matchesFilter).slice(-MAX_DOM_LINES);
    for (const entry of filtered) {
      frag.appendChild(createLogRow(entry));
    }
    logStream.innerHTML = "";
    logStream.appendChild(frag);
    if (autoScroll) {
      logStream.scrollTop = logStream.scrollHeight;
    }
  }

  function appendEntry(entry) {
    allEntries.push(entry);
    if (allEntries.length > 2000) allEntries.shift();
    updateCounters();

    if (isPaused) return;
    if (!matchesFilter(entry)) return;

    logStream.appendChild(createLogRow(entry));
    while (logStream.children.length > MAX_DOM_LINES) {
      logStream.removeChild(logStream.firstChild);
    }
    if (autoScroll) {
      logStream.scrollTop = logStream.scrollHeight;
    }
  }

  function setSseStatus(status, label) {
    sseStatusPill.className = `sse-pill ${status}`;
    sseStatusPill.textContent = label;
  }

  function connectSSE() {
    if (evtSource) evtSource.close();
    setSseStatus("connecting", "CONNECTING");
    evtSource = new EventSource("/api/logs/stream");

    evtSource.onopen = () => {
      setSseStatus(isPaused ? "paused" : "live", isPaused ? "PAUSED" : "LIVE");
    };

    evtSource.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.event === "init") {
          allEntries.length = 0;
          (data.logs || []).forEach(e => allEntries.push(e));
          updateCounters();
          rerenderStream();
          setSseStatus(isPaused ? "paused" : "live", isPaused ? "PAUSED" : "LIVE");
        } else if (data.event === "log" && data.entry) {
          appendEntry(data.entry);
        }
      } catch (e) {
        console.warn("SSE parse error:", e);
      }
    };

    evtSource.onerror = () => {
      setSseStatus("offline", "RECONNECTING");
    };
  }

  async function refreshSnapshot() {
    try {
      const [snapRes, kaggleRes] = await Promise.all([
        fetch("/api/logs/snapshot"),
        fetch("/api/config/remote-url/test").catch(() => null),
      ]);
      const snap = await snapRes.json();
      const kaggle = kaggleRes && kaggleRes.ok ? await kaggleRes.json() : null;

      sysMode.textContent = (snap.system && snap.system.execution_mode) || "—";
      if (kaggle) {
        sysKaggle.textContent = kaggle.is_online ? "ONLINE" : "OFFLINE";
        sysKaggle.style.color = kaggle.is_online ? "#34d399" : "#f87171";
      } else {
        sysKaggle.textContent = "UNKNOWN";
      }

      sysSnapshotBox.textContent = JSON.stringify(
        {
          system: snap.system,
          kaggle_online: kaggle ? kaggle.is_online : null,
          kaggle_details: kaggle ? kaggle.details : null,
          log_counts: snap.log_counts,
        },
        null,
        2
      );

      const runs = [...(snap.active_runs || []), ...(snap.recent_runs || [])];
      const seen = new Set();
      const uniqueRuns = runs.filter(r => {
        if (!r || !r.id || seen.has(r.id)) return false;
        seen.add(r.id);
        return true;
      }).slice(0, 8);

      if (!uniqueRuns.length) {
        runsPanel.innerHTML = `<div class="diag-empty">Chưa có run nào được ghi nhận trong bộ nhớ.</div>`;
      } else {
        runsPanel.innerHTML = uniqueRuns.map(r => {
          const last = r.last_step ? `${r.last_step.agent || ""}: ${r.last_step.action || ""}` : "—";
          return `
            <div class="run-card" data-run="${escapeHtml(r.id)}" title="Click để lọc log theo ${escapeHtml(r.id)}">
              <div class="run-card-top">
                <strong style="color:#7dd3fc;">${escapeHtml(r.id)}</strong>
                <span class="run-status ${escapeHtml(r.status)}">${escapeHtml(r.status)}</span>
              </div>
              <div class="run-query">${escapeHtml(r.query || "(no query)")}</div>
              <div class="run-meta">Mode: ${escapeHtml(r.mode || "—")} • Steps: ${r.steps_count}</div>
              <div class="run-meta">Last: ${escapeHtml(last)}</div>
              ${r.error ? `<div class="run-meta" style="color:#f87171;">Err: ${escapeHtml(r.error)}</div>` : ""}
            </div>
          `;
        }).join("");
      }
    } catch (e) {
      sysSnapshotBox.textContent = `Snapshot error: ${e.message}`;
    }
  }

  // Click on run-tag or run-card filters logs by run_id
  document.addEventListener("click", (e) => {
    const tag = e.target.closest("[data-run]");
    if (tag) {
      const rid = tag.dataset.run;
      searchInput.value = rid;
      keywordFilter = rid.toLowerCase();
      rerenderStream();
    }
  });

  levelFilterGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".f-btn");
    if (!btn) return;
    levelFilterGroup.querySelectorAll(".f-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    levelFilter = btn.dataset.level;
    rerenderStream();
  });

  componentFilter.addEventListener("change", () => {
    compFilter = componentFilter.value;
    rerenderStream();
  });

  searchInput.addEventListener("input", () => {
    keywordFilter = searchInput.value.trim().toLowerCase();
    rerenderStream();
  });

  pauseBtn.addEventListener("click", () => {
    isPaused = !isPaused;
    pauseBtn.textContent = isPaused ? "Resume" : "Pause";
    pauseBtn.classList.toggle("active", isPaused);
    setSseStatus(isPaused ? "paused" : "live", isPaused ? "PAUSED" : "LIVE");
    if (!isPaused) rerenderStream();
  });

  autoScrollBtn.addEventListener("click", () => {
    autoScroll = !autoScroll;
    autoScrollBtn.textContent = autoScroll ? "Auto-scroll: ON" : "Auto-scroll: OFF";
    autoScrollBtn.classList.toggle("active", autoScroll);
    if (autoScroll) logStream.scrollTop = logStream.scrollHeight;
  });

  clearLogsBtn.addEventListener("click", async () => {
    await fetch("/api/logs/clear", { method: "POST" }).catch(() => {});
    allEntries.length = 0;
    updateCounters();
    rerenderStream();
  });

  refreshSnapBtn.addEventListener("click", refreshSnapshot);

  copyAiCtxBtn.addEventListener("click", async () => {
    const orig = copyAiCtxBtn.textContent;
    copyAiCtxBtn.textContent = "Generating...";
    try {
      const res = await fetch("/api/logs/snapshot");
      const snap = await res.json();
      const tailLogs = allEntries.slice(-120).map(e =>
        `[${e.ts}] [${e.level}] [${e.component}]${e.run_id ? ` [${e.run_id}]` : ""} ${e.message}${e.exc_text ? "\n" + e.exc_text : ""}`
      ).join("\n");

      const bundle = [
        "# AI Diagnostic Context (ResearchDesk)",
        `Generated: ${snap.generated_at}`,
        "",
        "## System",
        "```json",
        JSON.stringify(snap.system, null, 2),
        "```",
        "",
        "## Active & Recent Runs",
        "```json",
        JSON.stringify({ active_runs: snap.active_runs, recent_runs: snap.recent_runs }, null, 2),
        "```",
        "",
        "## Recent Warnings & Errors",
        "```json",
        JSON.stringify(snap.recent_errors, null, 2),
        "```",
        "",
        "## Tail Logs (last 120)",
        "```text",
        tailLogs,
        "```",
      ].join("\n");

      await navigator.clipboard.writeText(bundle);
      copyAiCtxBtn.textContent = "Copied AI Context!";
    } catch (e) {
      copyAiCtxBtn.textContent = "Copy Failed";
    }
    setTimeout(() => { copyAiCtxBtn.textContent = orig; }, 1800);
  });

  connectSSE();
  refreshSnapshot();
  setInterval(refreshSnapshot, 5000);
});
