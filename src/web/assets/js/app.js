/**
 * ResearchDesk — Antigravity 2.0 Ultra-Minimalist Multi-Agent Client
 * With Full Chat History Persistence & Session Restoring
 */

document.addEventListener("DOMContentLoaded", () => {
  // Navigation & Sections
  const chatHistoryList = document.getElementById("chatHistoryList");
  const historyCountBadge = document.getElementById("historyCountBadge");
  const docCountBadge = document.getElementById("docCountBadge");

  // Document Vault Elements
  const docList = document.getElementById("docList");
  const docCount = document.getElementById("docCountBadge");
  const docSearchInput = document.getElementById("docSearchInput");
  const activeDocName = document.getElementById("activeDocName");
  const activeScopeBar = document.getElementById("activeScopeBar");
  const autoScoutToggleBtn = document.getElementById("autoScoutToggleBtn");

  // Message Canvas Elements
  const messageFeed = document.getElementById("messageFeed");
  const welcomeHero = document.getElementById("welcomeHero");
  const promptInput = document.getElementById("promptInput");
  const sendBtn = document.getElementById("sendBtn");
  const sidebar = document.getElementById("sidebar");
  const sidecar = document.getElementById("sidecar");
  const toggleSidebarBtn = document.getElementById("toggleSidebarBtn");
  const toggleSidecarBtn = document.getElementById("toggleSidecarBtn");
  const closeSidecarBtn = document.getElementById("closeSidecarBtn");
  const sidecarEvidenceList = document.getElementById("sidecarEvidenceList");
  const evidenceCountBadge = document.getElementById("evidenceCountBadge");
  const pdfFrame = document.getElementById("pdfFrame");
  const newChatBtn = document.getElementById("newChatBtn");
  const suggestionCards = document.querySelectorAll(".suggestion-card");
  const sidecarTabs = document.querySelectorAll(".tab-btn");

  // Model & Kaggle Popover Controls
  const modelDropdownBtn = document.getElementById("modelDropdownBtn");
  const agentMatrixPopover = document.getElementById("agentMatrixPopover");
  const closePopoverBtn = document.getElementById("closePopoverBtn");
  const kaggleUrlInput = document.getElementById("kaggleUrlInput");
  const saveKaggleBtn = document.getElementById("saveKaggleBtn");
  const activeModelLabel = document.getElementById("activeModelLabel");
  const kaggleStatusBadge = document.getElementById("kaggleStatusBadge");
  const uploadPdfBtn = document.getElementById("uploadPdfBtn");
  const pdfFileInput = document.getElementById("pdfFileInput");
  const autoSelectBestBtn = document.getElementById("autoSelectBestBtn");
  const quickSelectBtns = document.querySelectorAll(".quick-select-btn");
  const quickActivePill = document.getElementById("quickActivePill");
  const MODE_LABELS = {
    gemini: "Gemini API",
    cpu_min: "CPU Min",
    cpu_max: "CPU Max",
    gpu_finetune: "GPU Finetune",
    gpu_ft: "GPU Finetune",
    gpu_max: "GPU Max",
    kaggle_fn: "GPU Finetune",
    kaggle_max: "GPU Max",
    hybrid: "Hybrid",
    custom: "Tùy biến",
  };

  function normalizeClientMode(raw) {
    if (typeof raw !== "string") return "";
    const cleaned = raw.trim().toLowerCase();
    if (!cleaned) return "";
    if (cleaned === "gpu_ft" || cleaned === "kaggle_fn" || cleaned === "fn" || cleaned === "ft") return "gpu_finetune";
    if (cleaned === "kaggle_max" || cleaned === "kaggle" || cleaned === "model") return "gpu_max";
    if (cleaned === "api" || cleaned === "local_api") return "gemini";
    if (cleaned === "auto" || cleaned === "optimal") return "hybrid";
    return cleaned;
  }

  function resolveRunExecutionMode(data, messageCard = null) {
    const direct = normalizeClientMode(
      data?.execution_mode || data?.mode || data?.result?.execution_mode || data?.result?.mode
    );
    if (direct) return direct;

    const cfg = data?.run_manifest?.configuration;
    if (cfg && typeof cfg === "object") {
      const override = normalizeClientMode(cfg.mode_override);
      if (override) return override;
      if (cfg.agent_modes && typeof cfg.agent_modes === "object") {
        const vals = Object.values(cfg.agent_modes).map(normalizeClientMode).filter(Boolean);
        if (vals.length > 0) {
          const unique = new Set(vals);
          return unique.size === 1 ? vals[0] : "custom";
        }
      }
      const execMode = normalizeClientMode(cfg.execution_mode);
      if (execMode) return execMode;
    }

    const traces = Array.isArray(data?.reasoning_trace)
      ? data.reasoning_trace
      : (Array.isArray(data?.events) ? data.events.map(e => e?.details).filter(Boolean) : []);
    const tracePrefixes = [
      ["hybrid_", "hybrid"],
      ["gpu_finetune_", "gpu_finetune"],
      ["gpu_ft_", "gpu_finetune"],
      ["kaggle_fn_", "gpu_finetune"],
      ["gpu_max_", "gpu_max"],
      ["kaggle_max_", "gpu_max"],
      ["gemini_", "gemini"],
      ["cpu_max_", "cpu_max"],
      ["cpu_min_", "cpu_min"],
    ];
    for (let i = traces.length - 1; i >= 0; i--) {
      const t = traces[i];
      if (!t || typeof t !== "object") continue;
      const act = String(t.action || "").trim().toLowerCase();
      const ag = String(t.agent || t.node || "").trim().toLowerCase();
      for (const [prefix, modeName] of tracePrefixes) {
        if (act.startsWith(prefix) || ag.startsWith(prefix)) {
          return modeName;
        }
      }
    }

    if (messageCard && messageCard._submittedMode) {
      return normalizeClientMode(messageCard._submittedMode);
    }
    return normalizeClientMode(getCurrentSelectedMode());
  }
  const agentModelSelects = document.querySelectorAll(".agent-model-select");

  const clearAllHistoryBtn = document.getElementById("clearAllHistoryBtn");
  const deleteDocsBtn = document.getElementById("deleteDocsBtn");
  const delDocsCountBadge = document.getElementById("delDocsCountBadge");
  const docBulkBar = document.getElementById("docBulkBar");
  const selectAllDocsChk = document.getElementById("selectAllDocsChk");
  const confirmBulkDelDocsBtn = document.getElementById("confirmBulkDelDocsBtn");
  const cancelBulkDelDocsBtn = document.getElementById("cancelBulkDelDocsBtn");

  const state = {
    documents: [],
    runs: [],
    sessions: [],
    activeSessionId: localStorage.getItem("researchdesk_active_session") || null,
    selectedDocId: null,
    checkedDocIds: new Set(),
    docSelectMode: false,
    activeRunId: null,
    autoScout: false,
    isKaggleOnline: false,
    isGeminiOnline: true,
    publicDemoMode: false,
    adminAccess: true,
    serverlessRemote: false,
    maxReflectionLoops: parseInt(localStorage.getItem("researchdesk_loops") || "2", 10),
  };

  const BYOK_STORAGE_KEY = "researchdesk_byok_gemini_key";
  const DEVICE_ID_STORAGE_KEY = "researchdesk_device_fp";

  function computeNonInvasiveDeviceId() {
    try {
      const existing = (localStorage.getItem(DEVICE_ID_STORAGE_KEY) || "").trim();
      if (/^[a-zA-Z0-9_\-]{16,64}$/.test(existing)) return existing;
    } catch (_) {}
    // Non-invasive deterministic-plus-random device fingerprint (safe across browsers & VM sandboxes)
    const nav = typeof navigator !== "undefined" ? navigator : {};
    const scr = typeof screen !== "undefined" ? screen : (typeof window !== "undefined" && window.screen ? window.screen : {});
    let tz = "";
    try { tz = String(Intl.DateTimeFormat().resolvedOptions().timeZone || ""); } catch (_) {}
    const parts = [
      nav.platform || "",
      nav.language || "",
      String(nav.hardwareConcurrency || ""),
      String(scr.width || "") + "x" + String(scr.height || ""),
      tz,
    ].join("|");
    let h1 = 0x811c9dc5;
    let h2 = 0x9e3779b9;
    for (let i = 0; i < parts.length; i++) {
      const ch = parts.charCodeAt(i);
      h1 = Math.imul(h1 ^ ch, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ (ch + i), 0x85ebca6b) >>> 0;
    }
    const rnd = (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function")
      ? Array.from(crypto.getRandomValues(new Uint8Array(6))).map(b => b.toString(16).padStart(2, "0")).join("")
      : Math.random().toString(16).slice(2, 14).padEnd(12, "0");
    const fp = `dev_${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}_${rnd}`;
    try { localStorage.setItem(DEVICE_ID_STORAGE_KEY, fp); } catch (_) {}
    return fp;
  }

  const CLIENT_DEVICE_ID = computeNonInvasiveDeviceId();

  function getStoredByokGeminiKey() {
    try {
      return (localStorage.getItem(BYOK_STORAGE_KEY) || "").trim();
    } catch (_) {
      return "";
    }
  }

  function getApiHeaders(extra = {}) {
    const headers = { ...extra };
    if (CLIENT_DEVICE_ID) {
      headers["X-Device-Id"] = CLIENT_DEVICE_ID;
    }
    const byokKey = getStoredByokGeminiKey();
    if (byokKey) {
      headers["X-Gemini-Api-Key"] = byokKey;
    }
    return headers;
  }

  function submitRunFeedback(runId, rating) {
    const cleanId = String(runId || "").trim();
    if (!cleanId) return;
    fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: cleanId, rating: rating || "" }),
    }).catch(() => {});
  }

  // Non-blocking Toast Notification helper (replaces intrusive browser alert())
  function showToast(message, type = "info", duration = 2800) {
    const container = document.getElementById("toastContainer");
    if (!container || !message) return;
    const item = document.createElement("div");
    item.className = `toast-item toast-${type}`;
    const dot = document.createElement("span");
    dot.className = "toast-dot";
    const textSpan = document.createElement("span");
    textSpan.textContent = String(message).replace(/\s*\n+\s*/g, " — ");
    item.append(dot, textSpan);
    container.appendChild(item);
    requestAnimationFrame(() => item.classList.add("visible"));
    const removeAfter = Math.max(1600, duration);
    setTimeout(() => {
      item.classList.remove("visible");
      setTimeout(() => {
        if (item.parentElement) item.parentElement.removeChild(item);
      }, 220);
    }, removeAfter);
  }
  window.showResearchDeskToast = showToast;

  // ==================== AGENT MOTION STUDIO & LIVE PDF OVERLAY (WAVE 25 + PR 1 SHARED SESSION) ====================
  let activeWorkspaceView = "research";
  let pendingPdfCitationCursor = null;

  const sharedMotionSession = (window.ResearchDeskMotionSession && typeof window.ResearchDeskMotionSession.createMotionSession === "function")
    ? window.ResearchDeskMotionSession.createMotionSession(window.ResearchDeskMotion)
    : null;
  if (sharedMotionSession) {
    window.ResearchDeskActiveMotionSession = sharedMotionSession;
  }

  function resolveMotionDocumentStrict(docRef, { allowUniqueNameFallback = true, preferredDocs = null } = {}) {
    if (!docRef) return null;
    const raw = typeof docRef === "object"
      ? String(docRef.catalog_id || docRef.catalogId || docRef.document_id || docRef.documentId || docRef.id || docRef.doc_id || docRef.docId || "").trim()
      : String(docRef).trim();
    const rawName = typeof docRef === "object"
      ? String(docRef.doc_name || docRef.docName || docRef.document_name || docRef.title || docRef.name || "").trim()
      : "";
    const catalog = Array.isArray(preferredDocs) && preferredDocs.length > 0
      ? preferredDocs
      : (Array.isArray(state.documents) ? state.documents : []);

    // 1. Strict exact ID match first (never fall back to selectedDocId or docs[0]!)
    if (raw) {
      const exactId = catalog.find(d => d && (
        String(d.id || "") === raw ||
        String(d.doc_id || "") === raw ||
        String(d.document_id || "") === raw
      ));
      if (exactId) return exactId;
      // Also check global catalog if preferredDocs didn't contain it
      if (preferredDocs && Array.isArray(state.documents)) {
        const globalExact = state.documents.find(d => d && (
          String(d.id || "") === raw ||
          String(d.doc_id || "") === raw ||
          String(d.document_id || "") === raw
        ));
        if (globalExact) return globalExact;
      }
      // If caller gave an explicit ID that doesn't exist, check if it matches a UNIQUE display name ONLY when not clearly an unknown ID
      if (!allowUniqueNameFallback) return null;
    }

    // 2. Only allow display-name lookup if missing explicit ID AND name is strictly unique across catalog!
    const nameCandidate = !raw ? rawName : raw;
    if (allowUniqueNameFallback && nameCandidate) {
      const normTarget = normalizeDocLookupKey(nameCandidate);
      if (normTarget) {
        const exactNameHits = catalog.filter(d => d && (
          String(d.name || "").trim() === nameCandidate ||
          String(d.title || "").trim() === nameCandidate
        ));
        if (exactNameHits.length === 1) return exactNameHits[0];
        if (exactNameHits.length > 1) return null; // Ambiguous duplicate display name -> DO NOT guess!

        const normHits = catalog.filter(d => {
          if (!d) return false;
          const dNormName = normalizeDocLookupKey(d.name || d.title || "");
          return Boolean(dNormName && dNormName === normTarget);
        });
        if (normHits.length === 1) return normHits[0];
        if (normHits.length > 1) return null; // Ambiguous duplicate display name -> DO NOT guess!
      }
    }
    return null;
  }

  function buildMotionSessionMeta(sessionObj = null, runObj = null) {
    const docs = [];
    const seen = new Set();
    const aliases = {};
    const pushDoc = (d) => {
      if (!d || !d.id || seen.has(d.id)) return;
      seen.add(d.id);
      docs.push(d);
      aliases[String(d.id)] = d.id;
      if (d.name) aliases[String(d.name)] = d.id;
      if (d.title) aliases[String(d.title)] = d.id;
    };
    if (runObj && Array.isArray(runObj.documents)) {
      runObj.documents.forEach(d => {
        if (d && typeof d === "object" && d.id) {
          pushDoc({ ...resolveMotionDocumentStrict(d.id, { allowUniqueNameFallback: false }), ...d });
        }
      });
    }
    if (runObj && Array.isArray(runObj.document_ids)) {
      runObj.document_ids.forEach(id => {
        const resolved = resolveMotionDocumentStrict(id, { allowUniqueNameFallback: true });
        if (resolved) pushDoc(resolved);
      });
    }
    if (runObj && Array.isArray(runObj.live_progress?.documents)) {
      runObj.live_progress.documents.forEach(d => {
        if (d && typeof d === "object" && d.id) {
          pushDoc({ ...resolveMotionDocumentStrict(d.id, { allowUniqueNameFallback: false }), ...d });
        }
      });
    }
    if (sessionObj && sessionObj.document_id) {
      const sDoc = resolveMotionDocumentStrict(sessionObj.document_id, { allowUniqueNameFallback: true });
      if (sDoc) pushDoc(sDoc);
    }
    // Never mix currently checked draft documents into a historical run that already has or owns its scope!
    const runStatus = String(runObj?.status || "").toLowerCase();
    const isHistoricalRun = Boolean(runObj && (runStatus === "completed" || runStatus === "failed" || runStatus === "cancelled" || Array.isArray(runObj.document_ids)));
    if (docs.length === 0 && !isHistoricalRun) {
      if (state.checkedDocIds && state.checkedDocIds.size > 0) {
        state.checkedDocIds.forEach(id => {
          const d = resolveMotionDocumentStrict(id, { allowUniqueNameFallback: false });
          if (d) pushDoc(d);
        });
      } else if (state.selectedDocId) {
        const d = resolveMotionDocumentStrict(state.selectedDocId, { allowUniqueNameFallback: false });
        if (d) pushDoc(d);
      }
    }
    return {
      documents: docs,
      aliases,
      sessionId: sessionObj?.id || runObj?.session_id || state.activeSessionId || null,
      runId: runObj?.id || null,
    };
  }

  const pdfAgentOverlay = (window.ResearchDeskMotion && typeof window.ResearchDeskMotion.createPdfAgentOverlay === "function")
    ? window.ResearchDeskMotion.createPdfAgentOverlay({
        session: sharedMotionSession,
        computeExactHighlightRects: computeExactHighlightRectsForTheatre,
        getPageSlot: (p) => pdfPageSlots.get(p),
        getPdfScale: () => currentPdfScale,
        getMountedDocId: () => currentPdfDocId,
        getMountedDocName: () => currentPdfDocName,
        getMountedDocSha256: getMountedPdfSha256,
        getRenderJobId: () => pdfRenderJobCounter,
        ensurePageRendered: (p) => ensurePdfPageRendered(p, pdfRenderJobCounter),
      })
    : null;
  let activeLiveSidecarSync = null;

  const agentMotionStudio = (window.ResearchDeskMotion && typeof window.ResearchDeskMotion.createAgentMotionStudio === "function")
    ? window.ResearchDeskMotion.createAgentMotionStudio({
        session: sharedMotionSession,
        onJumpToPdfPage: ({ page, docId, quote, figureBox, agentLabel, color, regions, ...metadata }) => {
          pendingPdfCitationCursor = {
            agentLabel: agentLabel || "Reader • Đối chiếu",
            actionText: `Đối chiếu Trang ${page}`,
            color: color || "#004ac6",
          };
          switchWorkspaceView("research");
          jumpToPdfPage(page || 1, docId || null, quote || null, {
            exactDocument: Boolean(docId),
            sha256: metadata.document_sha256,
            regions: pdfRegionsForEvidence({ ...metadata, regions }, page),
            figureBox: figureBox ? { ...metadata, page, ...figureBox } : null,
          });
        },
        onRequestResearchView: () => switchWorkspaceView("research"),
      })
    : null;

  function extractCleanAnswerHtmlForTheatre(data) {
    if (!data || typeof data !== "object") return "";
    const rawEvidence = data?.result?.evidence ?? data?.evidence ?? data?.evidence_spans;
    const evidence = Array.isArray(rawEvidence) ? rawEvidence : [];
    const figures = data?.result?.figures ?? data?.figures ?? [];
    const citations = readCitationReferences(data, evidence, figures);
    const singleDoc = isSingleDocumentMode(data, citations, evidence);
    const report = (data.report || data.final_report || (data.result && data.result.report) || "").trim();
    const rawClean = report.replace(/<!--\s*DUAL_REPORT_SPLIT\s*-->[\s\S]*$/i, "").trim();
    let body = rawClean.replace(
      /^(?:>\s*)?(?:\*\*)?(?:Độ\s+tin\s+cậy\s+thấp|Low\s+confidence|Mâu\s+thuẫn\s+với\s+nguồn|Contradicted|Bằng\s+chứng\s+một\s+phần|Partial\s+Evidence|Chưa\s+đủ\s+bằng\s+chứng|Insufficient\s+Evidence|Kiểm\s+chứng\s+thất\s+bại|Verification\s+Failed)\.?(?:\*\*)?[^\n]*\s*\n+/i,
      ""
    ).trim();

    let mainAnswer = "";
    const sec1 = body.match(
      /##\s*1\.\s*(?:Nội\s*dung\s*Trả\s*lời(?:\s*&\s*Luận\s*điểm\s*Đã\s*Xác\s*minh)?|Verified\s*Answer(?:\s*&\s*Key\s*Findings)?|Tóm\s*tắt\s*Tổng\s*quan|Executive\s*Summary)[^\n]*\n([\s\S]*?)(?=\n##\s*[2-9]\.|\n#\s+[A-ZÀ-ỸĐ0-9]|\n<!--|$)/i
    );
    const direct = body.match(/(?:>\s*\*\*Câu trả lời Trực tiếp:\*\*|###\s*Câu trả lời Trực tiếp)[\s\*]*([\s\S]*?)(?=\n---|##\s*1|$)/i);
    if (sec1 && sec1[1].trim()) {
      mainAnswer = sec1[1].trim();
    } else if (direct && direct[1].trim()) {
      mainAnswer = direct[1].trim();
    } else if (body) {
      mainAnswer = body
        .replace(/^#\s+(?:Báo cáo Nghiên cứu|Research Report|Thông báo Hệ thống|System Notice)[^\n]*\n+/i, "")
        .replace(/^>\s*\*\*(?:Trạng thái Thẩm định|Verification Status|Trạng thái|Status):\*\*[^\n]*\n+/im, "")
        .replace(/^>\s*\*\*(?:Độ tin cậy đối soát \(NLI\)|NLI Verification Confidence):\*\*[^\n]*\n+/im, "")
        .replace(/^-{3,}\s*\n+/m, "")
        .replace(/\n+(?:###?\s*(?:Nguồn trích dẫn PDF|PDF Evidence References|2\.\s*Danh mục Tài liệu Trích dẫn|2\.\s*Evidence References)[\s\S]*)$/i, "")
        .trim();
    }
    if (!mainAnswer && data.answer) mainAnswer = String(data.answer).trim();
    if (!mainAnswer && Array.isArray(data.verified_claims) && data.verified_claims.length > 0) {
      mainAnswer = data.verified_claims.map((c, i) => `${i + 1}. ${c.claim || c.text || c.evidence}`).join("\n\n");
    }
    if (!mainAnswer) return "";
    const displayAnswer = singleDoc ? stripSingleDocFilenameCitations(mainAnswer) : mainAnswer;
    try {
      return renderMarkdown(displayAnswer, citations, { singleDoc });
    } catch (_) {
      return `<p>${escapeHtml(displayAnswer)}</p>`;
    }
  }

  function documentFileUrl(id, hash) {
    const validSha = typeof hash === "string" && /^[a-f0-9]{64}$/i.test(hash.trim()) ? hash.trim() : "";
    return `/api/documents/${encodeURIComponent(id)}/file` + (validSha ? "?sha256=" + encodeURIComponent(validSha) : "");
  }

  function getMountedPdfSha256() {
    if (!currentPdfDoc || !currentPdfDocId) return null;
    return currentPdfSha256;
  }

  function catalogPdfUrl(id) {
    const doc = state.documents.find(d => d.id === id);
    return documentFileUrl(id, doc?.document_sha256 || doc?.sha256);
  }

  // Carry occurrence identity across citation buttons, replay, and the sidecar.
  // Only the verified descriptor from the backend can authorize a box-only hit.
  function pdfRegionsForEvidence(item, page) {
    const sha = item.document_sha256 || item.sha256;
    const identity = {
      page, document_sha256: sha, occurrence_id: item.occurrence_id,
      extraction_method: item.extraction_method, unit_type: item.unit_type,
      region_verified: item.region_verified === true,
    };
    if (item.pdfjs_region && typeof item.pdfjs_region === "object") {
      return [{ ...identity, ...item.pdfjs_region, region_verified: item.region_verified === true }];
    }
    if (Array.isArray(item.regions) && item.regions.length) {
      return item.regions.map(region => ({ ...identity, ...region }));
    }
    const { normalized_bbox, visual_bbox, bbox, coordinate_space, page_rotation } = item;
    return (normalized_bbox || visual_bbox || bbox)
      ? [{ ...identity, normalized_bbox, visual_bbox, bbox, coordinate_space, page_rotation }] : [];
  }

  async function loadPdfForTheatre(runData, sessionMeta, preferredDocId = null) {
    if (typeof window.pdfjsLib === "undefined") return null;
    try {
      window.pdfjsLib.GlobalWorkerOptions.workerSrc = "assets/vendor/pdf.worker.min.js";
      let targetDoc = null;
      const runDocs = Array.isArray(sessionMeta?.documents) ? sessionMeta.documents : null;
      // 1. Source navigation: STRICT resolution when explicit preferredDocId is requested (NEVER fall back to selected/first doc! D02)
      if (preferredDocId) {
        targetDoc = resolveMotionDocumentStrict(preferredDocId, {
          allowUniqueNameFallback: true,
          preferredDocs: runDocs,
        });
        if (!targetDoc) {
          recordMotionUiMetric("sourceErrors", 1);
          return null;
        }
      } else {
        // 2. Default initial load only when no explicit source doc was requested
        const candidates = [];
        if (Array.isArray(sessionMeta?.documents)) {
          sessionMeta.documents.forEach(d => { if (d && d.id) candidates.push(d.id); });
        }
        if (runData?.document_id) candidates.push(runData.document_id);
        if (Array.isArray(runData?.document_ids)) runData.document_ids.forEach(id => candidates.push(id));
        const traces = Array.isArray(runData?.reasoning_trace) ? runData.reasoning_trace : [];
        for (const ev of traces) {
          if (ev && ev.action === "citation_audit" && ev.citation_audit && Array.isArray(ev.citation_audit.references)) {
            ev.citation_audit.references.forEach(r => {
              if (r?.catalog_id) candidates.push(r.catalog_id);
              if (r?.document_id) candidates.push(r.document_id);
            });
          }
        }
        const evs = runData?.evidence_spans || runData?.evidence || [];
        if (Array.isArray(evs)) {
          evs.forEach(e => {
            if (e?.document_id) candidates.push(e.document_id);
            if (e?.doc_id) candidates.push(e.doc_id);
          });
        }
        if (state.selectedDocId) candidates.push(state.selectedDocId);

        for (const c of candidates) {
          const resolved = resolveMotionDocumentStrict(c, { allowUniqueNameFallback: true, preferredDocs: runDocs });
          if (resolved && resolved.id) {
            targetDoc = resolved;
            break;
          }
        }
      }
      if (!targetDoc) return null;
      const catalogDoc = state.documents.find(d => d && d.id === targetDoc.id) || null;
      const resolvedSha = targetDoc.document_sha256 || targetDoc.sha256 || catalogDoc?.document_sha256 || catalogDoc?.sha256 || null;
      const url = documentFileUrl(targetDoc.id, resolvedSha);
      recordMotionUiMetric("pdfLoads", 1);
      const pdfDoc = await getOrLoadPdfDocument(url);
      return { pdfDoc, docName: targetDoc.title || targetDoc.name || "Tài liệu PDF gốc", docId: targetDoc.id };
    } catch (err) {
      console.warn("[Theatre] Failed to load PDF:", err);
      return null;
    }
  }

  function resolveEvidenceTargetsForTheatre(data) {
    if (!data || typeof data !== "object") return [];
    const rawEvidence = data?.result?.evidence ?? data?.evidence ?? data?.evidence_spans;
    const evidence = Array.isArray(rawEvidence) ? rawEvidence : [];
    const figures = data?.result?.figures ?? data?.figures ?? [];
    let citationsMap = new Map();
    try {
      const res = readCitationReferences(data, evidence, figures);
      if (res instanceof Map) citationsMap = res;
    } catch (_) {
      citationsMap = new Map();
    }

    // Collect truthful Fact-Checker verified/rejected evidence IDs for 4-state highlighting
    const verifiedEvIds = new Set();
    const rejectedEvIds = new Set();
    const collectIds = (claims, bucket) => {
      if (!Array.isArray(claims)) return;
      for (const c of claims) {
        if (!c || typeof c !== "object") continue;
        const arr = Array.isArray(c.evidence_ids) ? c.evidence_ids : (Array.isArray(c.supporting_evidence_ids) ? c.supporting_evidence_ids : []);
        arr.forEach(id => { if (id) bucket.add(String(id)); });
        if (c.evidence_id) bucket.add(String(c.evidence_id));
        if (c.source_unit_id) bucket.add(String(c.source_unit_id));
      }
    };
    collectIds(data?.verified_claims || data?.result?.verified_claims, verifiedEvIds);
    collectIds(data?.rejected_claims || data?.result?.rejected_claims, rejectedEvIds);
    const tracesForVer = Array.isArray(data?.reasoning_trace) ? data.reasoning_trace : [];
    for (const tr of tracesForVer) {
      if (!tr || typeof tr !== "object") continue;
      collectIds(tr.verified_claims, verifiedEvIds);
      collectIds(tr.rejected_claims, rejectedEvIds);
      if (Array.isArray(tr.verified_evidence_ids)) tr.verified_evidence_ids.forEach(id => verifiedEvIds.add(String(id)));
      if (Array.isArray(tr.rejected_evidence_ids)) tr.rejected_evidence_ids.forEach(id => rejectedEvIds.add(String(id)));
    }

    const normDocKey = (obj) => String(
      obj?.catalog_id || obj?.document_id || obj?.documentId || obj?.doc_id || obj?.docId || obj?.doc_name || obj?.document_name || ""
    ).trim().toLowerCase().replace(/\.pdf$/i, "");

    const targets = [];
    const seen = new Set();
    const pushTarget = (item, kindHint = "", isCited = false) => {
      if (!item || typeof item !== "object") return;
      const page = parseInt(item.page ?? item.page_no ?? item.page_number, 10);
      if (!Number.isSafeInteger(page) || page < 1) return;
      const itemDocKey = normDocKey(item);
      const quote = String(item.quote || item.text || item.snippet || item.excerpt || "").trim();
      const regions = pdfRegionsForEvidence(item, page);
      const figureBox = buildFigureBoxPayload(item);
      const unitId = String(item.source_unit_id || item.unit_id || "");
      const evId = String(item.evidence_id || item.id || "");
      const isEquation = unitId.startsWith("vis_eq_") || quote.includes("$$") || /\\(?:frac|sum|alpha|beta|theta|sigma|nabla|int)/i.test(quote);
      const isFigure = Boolean(figureBox || kindHint === "figure" || item.figure_id || /^figure\s+\d/i.test(String(item.label || "")));
      if (!quote && !isFigure && !regions.length) return;
      const docId = item.catalog_id || item.document_id || item.documentId || item.doc_id || null;
      const docName = item.doc_name || item.document_name || null;
      const dedupDoc = itemDocKey || normDocKey({ docId, docName }) || "_doc";
      const key = `${dedupDoc}:${page}:${quote.slice(0, 64)}:${isFigure ? "fig" : "txt"}`;
      const uniqueKey = (evId || unitId)
        ? `${dedupDoc}:${page}:id:${evId || unitId}:${isFigure ? "fig" : "txt"}`
        : `${key}:${quote.length}:${regions[0]?.bbox ? regions[0].bbox.join(",") : ""}`;
      const scopedKey = JSON.stringify([uniqueKey, item.document_sha256 || item.sha256, item.occurrence_id, item.figure_id]);
      if (seen.has(scopedKey)) return;
      seen.add(scopedKey);

      let verificationState = isCited ? "cited" : "retrieved";
      if ((evId && rejectedEvIds.has(evId)) || (unitId && rejectedEvIds.has(unitId))) {
        verificationState = "rejected";
      } else if ((evId && verifiedEvIds.has(evId)) || (unitId && verifiedEvIds.has(unitId))) {
        verificationState = "verified";
      }

      targets.push({
        page,
        quote,
        regions,
        figureBox,
        docId,
        docName,
        evidenceId: evId || null,
        sourceUnitId: unitId || null,
        document_sha256: item.document_sha256 || item.sha256,
        occurrence_id: item.occurrence_id,
        verificationState,
        label: item.label || item.ref_label || null,
        isFigure,
        isEquation,
        isCited,
      });
    };

    // 1. Highest priority: actually cited references from citation_audit / citation_references
    for (const c of citationsMap.values()) {
      if (c) pushTarget(c, c.figureBox ? "figure" : "citation", true);
    }
    // 2. Extracted figures
    if (Array.isArray(figures)) figures.forEach(f => pushTarget(f, "figure", true));
    // 3. Fallback evidence_spans (only used if no cited references exist or as secondary context)
    evidence.forEach(e => pushTarget(e, "evidence", false));
    return targets;
  }

  // One resolution per request. Geometry is local to this viewport and is never
  // reused after a zoom, rerender, page switch, or another evidence occurrence.
  function computeExactHighlightRectsForTheatre({
    slot, pageNo, quote = "", regions = [], figureBox = null, scale = 1,
    occurrence_id, document_sha256, unit_type, extraction_method, region_verified,
  } = {}) {
    const empty = (status = "PAGE_ONLY") => ({ status, ribbons: [], figureRect: null, clusterBounds: null });
    const vp = slot?.viewport;
    const slotPage = slot?.pageNo ?? slot?.wrapper?.dataset?.page;
    if (!vp || !Number.isSafeInteger(pageNo) || pageNo < 1 ||
        (slotPage != null && Number(slotPage) !== pageNo)) return empty();

    const effScale = vp.scale || scale;
    const onPage = reg => reg && [reg.page, reg.page_no, reg.pdfjs_region?.page]
      .every(p => p == null || Number(p) === pageNo);
    const sameSource = reg => (!reg?.document_sha256 || !document_sha256 || reg.document_sha256 === document_sha256) &&
      (!reg?.occurrence_id || !occurrence_id || reg.occurrence_id === occurrence_id);
    if (figureBox) {
      if (!onPage(figureBox) || !sameSource(figureBox) ||
          (figureBox.region_verified ?? region_verified) !== true ||
          !(figureBox.occurrence_id || occurrence_id) || !(figureBox.document_sha256 || document_sha256)) return empty();
      const rect = computeOverlayRectFromDescriptor(figureBox, vp, effScale);
      if (!rect || rect.width <= 4 || rect.height <= 4) return empty();
      return { status: "VERIFIED_FIGURE", ribbons: [], figureRect: rect, clusterBounds: rect };
    }

    const hints = Array.isArray(regions) ? regions : [];
    const local = hints.filter(onPage);
    if ((hints.length && !local.length) || local.some(r => !sameSource(r))) return empty();
    if (new Set(local.map(r => r.occurrence_id).filter(Boolean)).size > 1 ||
        new Set(local.map(r => r.document_sha256).filter(Boolean)).size > 1) return empty("AMBIGUOUS");
    const hasQuote = Boolean(String(quote || "").trim());
    const hasVerifiedLatexEquation = hasQuote &&
      (unit_type === "equation" || local.some(r => /^(?:equation|formula)$/i.test(r.unit_type || ""))) &&
      (/\$\$|\\(?:frac|alpha|beta|gamma|mu|sigma|theta|epsilon|sum|int|sqrt|widehat|leftarrow|log)/i.test(String(quote))) &&
      local.length > 0 &&
      local.every(reg =>
        (reg.region_verified ?? region_verified) === true &&
        (reg.document_sha256 || document_sha256) &&
        (reg.occurrence_id || occurrence_id)
      );
    let status = "EXACT_TEXT";
    let ribbons = [];
    if (hasQuote && !hasVerifiedLatexEquation && (slot.textContent || slot.textLayer)) {
      const match = applyYellowHighlightOnTextLayer(slot.textLayer || document.createElement("div"), quote, {
        pageNo, viewport: vp, scale: effScale, textContent: slot.textContent,
        textDivs: slot.textDivs, pageWrapper: slot.wrapper, regions: local, measureOnly: true,
      });
      if (match.location === "ambiguous") return empty("AMBIGUOUS");
      if (match.location === "outside_region") return empty();
      ribbons = match.ribbons || [];
    }

    // A mapped non-text source may have no PDF glyphs. Never turn a generic
    // chunk box, an ambiguous occurrence, or a contradictory text line into a hit.
    if (!ribbons.length) {
      status = "VERIFIED_REGION";
      for (const reg of local) {
        const proven = (reg.region_verified ?? region_verified) === true &&
          (reg.document_sha256 || document_sha256) && (reg.occurrence_id || occurrence_id);
        if (!proven) return empty();
        const visual = /^(?:equation|formula|table|ocr)$/i.test(reg.unit_type || unit_type || "") ||
          /^(?:ocr|vision)$/i.test(reg.extraction_method || extraction_method || "");
        if (hasQuote && !visual) return empty();
        const rect = computeOverlayRectFromDescriptor(reg, vp, effScale);
        if (!rect || rect.height > vp.height * 0.30 || rect.width <= 4 || rect.height <= 4) return empty();
        ribbons.push(rect);
      }
    }
    if (!ribbons.length) return empty();
    ribbons.sort((a, b) => (a.top - b.top) || (a.left - b.left));
    const left = Math.min(...ribbons.map(r => r.left));
    const top = Math.min(...ribbons.map(r => r.top));
    const right = Math.max(...ribbons.map(r => r.left + r.width));
    const bottom = Math.max(...ribbons.map(r => r.top + r.height));
    return { status, ribbons, figureRect: null, clusterBounds: { left, top, width: right - left, height: bottom - top } };
  }

  const agentTheatre = (window.ResearchDeskMotion && typeof window.ResearchDeskMotion.createAgentTheatre === "function")
    ? window.ResearchDeskMotion.createAgentTheatre({
        session: sharedMotionSession,
        getPlayback: () => sharedPlaybackController,
        isV2: () => isMotionUiV2Enabled(),
        onEvidenceUnlocated: (target) => {
          if (motionWorkspaceV2Controller && typeof motionWorkspaceV2Controller.markEvidenceUnlocated === "function") {
            const k = target?.key || target?.evidenceId || target?.sourceUnitId || `${target?.docId || "doc"}:${target?.page || 1}`;
            motionWorkspaceV2Controller.markEvidenceUnlocated(k, true);
          }
        },
        loadPdfForRun: loadPdfForTheatre,
        renderReportHtmlForRun: (runData) => isMotionUiV2Enabled() ? renderFullReport(runData) : extractCleanAnswerHtmlForTheatre(runData),
        resolveEvidenceTargetsForRun: resolveEvidenceTargetsForTheatre,
        computeExactHighlightRects: computeExactHighlightRectsForTheatre,
        onRequestResearchView: () => switchWorkspaceView("research"),
      })
    : null;

  function destroyInlineMotionStages() {
    if (!messageFeed) return;
    messageFeed.querySelectorAll(".message-card").forEach((card) => {
      if (card._inlineMotionStage && typeof card._inlineMotionStage.destroy === "function") {
        try { card._inlineMotionStage.destroy(); } catch (_) {}
      }
      card._inlineMotionStage = null;
    });
  }

  function pauseAllInlineMotionReplays() {
    if (!messageFeed) return;
    messageFeed.querySelectorAll(".message-card").forEach((card) => {
      if (card._inlineMotionStage && typeof card._inlineMotionStage.stopReplay === "function" &&
          typeof card._inlineMotionStage.isReplaying === "function" && card._inlineMotionStage.isReplaying()) {
        try { card._inlineMotionStage.stopReplay(); } catch (_) {}
      }
    });
  }

  let activeTheatrePane = "pdf";

  function renderFullReport(data) {
    if (!data || typeof data !== "object") {
      return `<div class="rdm-detail-box">Chưa có báo cáo.</div>`;
    }
    const rawReport = String(data.report || data.final_report || (data.result && data.result.report) || "").trim();
    const ansStatus = String(data.answer_status || data.result?.answer_status || "").trim();
    const verStatus = String(data.verification_status || data.result?.verification_status || "").trim();
    const warnings = [];
    if (data.error) warnings.push(String(data.error));
    if (data.warning) warnings.push(String(data.warning));
    if (Array.isArray(data.warnings)) warnings.push(...data.warnings.map(String));

    if (!rawReport) {
      const warnHtml = warnings.length
        ? `<div class="rdm-detail-box" style="margin-top:8px;color:#991b1b;">${warnings.map(w => `<div>${escapeHtml(w)}</div>`).join("")}</div>`
        : "";
      return `<div class="rdm-detail-box"><strong>Chưa có báo cáo</strong>${ansStatus ? ` · ${escapeHtml(ansStatus)}` : ""}</div>${warnHtml}`;
    }

    const rawEvidence = data?.result?.evidence ?? data?.evidence ?? data?.evidence_spans;
    const evidence = Array.isArray(rawEvidence) ? rawEvidence : [];
    const figures = data?.result?.figures ?? data?.figures ?? [];
    const citations = readCitationReferences(data, evidence, figures);
    const singleDoc = isSingleDocumentMode(data, citations, evidence);
    const metaBadges = [];
    if (ansStatus) metaBadges.push(`<span class="rdm-badge">Trạng thái: ${escapeHtml(ansStatus)}</span>`);
    if (verStatus) metaBadges.push(`<span class="rdm-badge">Kiểm chứng: ${escapeHtml(verStatus)}</span>`);
    const headerHtml = metaBadges.length ? `<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;">${metaBadges.join("")}</div>` : "";
    const warnBanner = warnings.length
      ? `<div style="margin-bottom:10px;padding:8px 10px;border-radius:8px;background:#fffbeb;border-left:3px solid #f59e0b;color:#92400e;font-size:12px;">${warnings.map(w => `<div>${escapeHtml(w)}</div>`).join("")}</div>`
      : "";
    return `${headerHtml}${warnBanner}${renderMarkdown(rawReport, citations, { singleDoc })}`;
  }

  function jumpToEvidence(item = {}) {
    if (!item || typeof item !== "object") return false;
    const rawDocRef = item.catalog_id || item.document_id || item.docId || item.doc_id || "";
    const rawDocName = item.doc_name || item.docName || item.document_name || "";
    const hasDocHint = Boolean(String(rawDocRef).trim() || String(rawDocName).trim());
    const strictDoc = hasDocHint
      ? resolveMotionDocumentStrict(
          rawDocRef ? { catalog_id: rawDocRef, document_id: rawDocRef, doc_name: rawDocName } : { doc_name: rawDocName },
          { allowUniqueNameFallback: !String(rawDocRef).trim() }
        )
      : null;

    if (hasDocHint && !strictDoc) {
      recordMotionUiMetric("sourceErrors", 1);
      if (typeof showToast === "function") {
        showToast("Nguồn tài liệu không còn khả dụng hoặc chưa xác định chính xác tệp.", "warning");
      }
      return false;
    }

    const page = Number(item.page ?? item.page_no);
    if (!strictDoc || !Number.isSafeInteger(page) || page < 1) return false;
    const targetDocId = strictDoc.id;
    const mountedSha = strictDoc.document_sha256 || strictDoc.sha256;
    if (item.document_sha256 && mountedSha && mountedSha !== item.document_sha256) {
      recordMotionUiMetric("sourceErrors", 1);
      window.showResearchDeskToast?.("Phiên bản tài liệu đã thay đổi.", "warning");
      return false;
    }
    const regions = pdfRegionsForEvidence(item, page);
    const figureBox = buildFigureBoxPayload(item);

    if (isMotionUiV2Enabled() && (activeWorkspaceView === "theatre" || activeWorkspaceView === "motion")) {
      // Preserve current playhead when switching pane to PDF (Section 10 / R03)
      switchWorkspaceView("theatre", { pane: "pdf", autoPlayIfReplay: false });
      if (agentTheatre && typeof agentTheatre.extractAndSweepTarget === "function") {
        agentTheatre.extractAndSweepTarget({
          agentKey: item.origin_role || item.role || "reader",
          target: {
            page,
            docId: targetDocId,
            docName: strictDoc ? (strictDoc.title || strictDoc.name) : rawDocName,
            unit_type: item.unit_type,
            extraction_method: item.extraction_method,
            quote: item.quote || "",
            regions,
            figureBox,
            evidenceId: item.evidence_id || item.evidenceId || null,
            sourceUnitId: item.source_unit_id || item.sourceUnitId || null,
            document_sha256: item.document_sha256,
            occurrence_id: item.occurrence_id,
            region_verified: item.region_verified === true,
          },
          autoScroll: true,
          instant: true,
          keepPrevious: true,
        });
      }
      return true;
    }

    jumpToPdfPage(page, targetDocId, item.quote || null, {
      exactDocument: Boolean(targetDocId),
      sha256: item.document_sha256,
      regions,
      figureBox,
    });
    return true;
  }

  function switchWorkspaceView(viewName = "research", { autoPlayIfReplay = false, pane = null } = {}) {
    const next = viewName === "motion" ? "motion" : (viewName === "theatre" ? "theatre" : "research");
    const resolvedPane = pane === "report" ? "report" : (pane === "pdf" ? "pdf" : (next === "motion" ? "map" : activeTheatrePane));
    if (next === "theatre" && (resolvedPane === "pdf" || resolvedPane === "report")) {
      activeTheatrePane = resolvedPane;
    }
    activeWorkspaceView = next;
    if (typeof isCompactViewport === "function" && isCompactViewport()) {
      if (typeof closeSidebarDrawer === "function") closeSidebarDrawer();
      if (next !== "research" && typeof closeSidecarDrawer === "function") closeSidecarDrawer();
    }
    document.body.classList.toggle("view-motion", next === "motion");
    document.body.classList.toggle("view-theatre", next === "theatre");
    document.querySelectorAll("[data-workspace-view]").forEach((btn) => {
      const btnView = btn.dataset.workspaceView;
      const btnPane = btn.dataset.workspacePane || null;
      const isMatch = btnView === next && (!btnPane || btnPane === resolvedPane);
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
    });
    if (next !== "research") {
      pauseAllInlineMotionReplays();
    }

    if (isMotionUiV2Enabled() && motionWorkspaceV2Controller) {
      if (next === "research") {
        if (sharedPlaybackController && typeof sharedPlaybackController.pause === "function") {
          try { sharedPlaybackController.pause(); } catch (_) {}
        }
        if (agentMotionStudio) agentMotionStudio.setVisible(false);
        if (agentTheatre) agentTheatre.setVisible(false);
      } else {
        const wasResearch = !document.body.classList.contains("rdm-v2-active");
        document.body.classList.add("rdm-v2-active");
        if (!motionWorkspaceV2Controller.isMounted()) {
          motionWorkspaceV2Controller.mount();
        }
        const targetCenterPane = next === "motion" ? "map" : resolvedPane;
        const curV2State = motionWorkspaceV2Controller.getState();
        if (curV2State.centerPane !== targetCenterPane) {
          motionWorkspaceV2Controller.setCenterPane(targetCenterPane);
        }
        const isClassicMapVisible = targetCenterPane === "map" && motionWorkspaceV2Controller.getState().mapMode === "classic";
        if (agentMotionStudio) {
          agentMotionStudio.setVisible(isClassicMapVisible, { autoPlayIfReplay: false });
          if (isClassicMapVisible && sharedMotionSession && typeof agentMotionStudio.syncToFrame === "function") {
            agentMotionStudio.syncToFrame(sharedMotionSession.getFrame());
          }
        }
        // Seek to step 0 BEFORE showing Theatre so mountTheatrePdf runs ONCE instead of aborting on seek(0)!
        let willAutoResume = false;
        if ((autoPlayIfReplay || wasResearch) && targetCenterPane !== "report" && sharedMotionSession && sharedPlaybackController) {
          const curFrame = sharedMotionSession.getFrame();
          const pbSt = sharedPlaybackController.getState();
          if (curFrame && !curFrame.isLive && curFrame.allEventCount >= 2 && !pbSt.isPlaying && pbSt.playhead >= pbSt.liveHead) {
            sharedPlaybackController.seek(0);
            willAutoResume = true;
          }
        }
        // Only activate Theatre PDF renderer when PDF pane is visible; report remains readable on PDF error!
        if (agentTheatre) {
          agentTheatre.setVisible(targetCenterPane === "pdf");
        }
        if (willAutoResume && sharedPlaybackController) {
          sharedPlaybackController.resume();
        }
      }
      if (next === "research") {
        document.body.classList.remove("rdm-v2-active");
        if (pendingSidecarSyncDocId && currentPdfDocId !== pendingSidecarSyncDocId) {
          const docToSync = pendingSidecarSyncDocId;
          pendingSidecarSyncDocId = null;
          viewDocumentInSidecar(docToSync, { preserveTab: true, openIfCollapsed: false, pageNo: 1 });
        }
      }
      return;
    }

    if (agentMotionStudio) {
      agentMotionStudio.setVisible(next === "motion", { autoPlayIfReplay });
    }
    if (agentTheatre) {
      agentTheatre.setVisible(next === "theatre");
    }
  }

  const persistedBackfillInFlight = new Map();
  const persistedBackfillUnsupportedRuns = new Set();

  async function backfillPersistedMotionEvents(runId, opts = {}) {
    const rid = String(runId || "").trim();
    const session = opts.session || sharedMotionSession;
    if (!rid || !session || typeof session.ingestPersistedEvents !== "function") {
      return { ok: false, skipped: true, fetched: 0, completeThrough: 0 };
    }
    if (persistedBackfillUnsupportedRuns.has(rid) && !opts.force) {
      return { ok: false, unsupported: true, fetched: 0, completeThrough: 0 };
    }
    if (persistedBackfillInFlight.has(rid)) {
      return persistedBackfillInFlight.get(rid);
    }

    const limit = Math.max(1, Math.min(500, parseInt(opts.limit || 200, 10) || 200));
    const maxPages = Math.max(1, Math.min(50, parseInt(opts.maxPages || 20, 10) || 20));
    const curFrame = typeof session.getFrame === "function" ? session.getFrame(rid) : null;

    let cursor = Number.isInteger(opts.afterSequence) && opts.afterSequence >= 0 ? opts.afterSequence : 0;
    if (
      !Number.isInteger(opts.afterSequence) &&
      curFrame &&
      curFrame.historyCoverage !== "step_replay" &&
      Array.isArray(curFrame.events) &&
      curFrame.events.length > 0
    ) {
      // Compute highest contiguous prefix already in store so we only fetch missing tail/gaps
      const seqs = curFrame.events
        .map(e => (e && Number.isInteger(e.sequence) && e.sequence > 0 ? e.sequence : 0))
        .filter(s => s > 0)
        .sort((a, b) => a - b);
      let contiguous = 0;
      for (const s of seqs) {
        if (s === contiguous + 1) contiguous = s;
        else if (s > contiguous + 1) break;
      }
      cursor = contiguous;
    }

    const task = (async () => {
      let totalFetched = 0;
      let completeThrough = 0;
      let hasMore = true;
      let pages = 0;
      let historyComplete = false;
      try {
        while (hasMore && pages < maxPages) {
          pages += 1;
          const url = `/api/runs/${encodeURIComponent(rid)}/motion-events?after_sequence=${encodeURIComponent(cursor)}&limit=${encodeURIComponent(limit)}`;
          const fetchOpts = opts.signal ? { signal: opts.signal } : undefined;
          const res = await fetch(url, fetchOpts);
          if (!res || res.status === 404 || res.status === 405 || res.status === 501) {
            persistedBackfillUnsupportedRuns.add(rid);
            return { ok: false, unsupported: true, fetched: totalFetched, completeThrough };
          }
          if (!res.ok) {
            return { ok: false, status: res.status, fetched: totalFetched, completeThrough };
          }
          const page = await res.json();
          const evs = Array.isArray(page?.events) ? page.events : [];
          completeThrough = Math.max(completeThrough, Number(page?.complete_through || 0) || 0);
          historyComplete = Boolean(page?.history_persisted_complete);
          if (evs.length > 0) {
            session.ingestPersistedEvents(rid, evs, { completeThrough });
            totalFetched += evs.length;
          } else if (completeThrough > 0) {
            session.ingestPersistedEvents(rid, [], { completeThrough });
          }
          const nextSeq = Number(page?.next_sequence || cursor) || cursor;
          hasMore = Boolean(page?.has_more) && nextSeq > cursor;
          cursor = nextSeq;
        }
        return {
          ok: true,
          fetched: totalFetched,
          completeThrough,
          hasMore,
          historyPersistedComplete: historyComplete,
        };
      } catch (err) {
        if (err && err.name === "AbortError") {
          return { ok: false, aborted: true, fetched: totalFetched, completeThrough };
        }
        return { ok: false, error: String(err?.message || err), fetched: totalFetched, completeThrough };
      } finally {
        persistedBackfillInFlight.delete(rid);
      }
    })();

    persistedBackfillInFlight.set(rid, task);
    return task;
  }

  function openMotionStudioForRun(runData) {
    if (!agentMotionStudio || !runData) {
      switchWorkspaceView("motion");
      return;
    }
    const meta = buildMotionSessionMeta(null, runData);
    if (sharedMotionSession && runData.id) {
      if (sharedMotionSession.getViewingRunId() !== String(runData.id)) {
        sharedMotionSession.setViewingRun(runData.id, runData, meta);
      }
      const f = sharedMotionSession.getFrame(runData.id);
      if (!f || f.hasHistoryGap || f.hasPrefixEviction || f.historyCoverage === "step_replay") {
        backfillPersistedMotionEvents(runData.id).catch(() => {});
      }
    }
    if (isMotionUiV2Enabled()) {
      switchWorkspaceView("motion", { autoPlayIfReplay: true });
      return;
    }
    agentMotionStudio.openRunReplay(runData, meta, { autoPlay: true });
    if (agentTheatre) agentTheatre.openRun(runData, meta);
    switchWorkspaceView("motion", { autoPlayIfReplay: true });
  }

  function openTheatreForRun(runData, { pane = "pdf" } = {}) {
    if (!agentTheatre || !runData) {
      switchWorkspaceView("theatre", { pane });
      return;
    }
    const meta = buildMotionSessionMeta(null, runData);
    if (sharedMotionSession && runData.id) {
      if (sharedMotionSession.getViewingRunId() !== String(runData.id)) {
        sharedMotionSession.setViewingRun(runData.id, runData, meta);
      }
      const f = sharedMotionSession.getFrame(runData.id);
      if (!f || f.hasHistoryGap || f.hasPrefixEviction || f.historyCoverage === "step_replay") {
        backfillPersistedMotionEvents(runData.id).catch(() => {});
      }
    }
    if (isMotionUiV2Enabled()) {
      agentTheatre.openRun(runData, meta);
      switchWorkspaceView("theatre", { pane, autoPlayIfReplay: pane === "pdf" });
      return;
    }
    agentTheatre.openRun(runData, meta);
    switchWorkspaceView("theatre", { pane });
  }

  function ensurePdfSidecarReadyForMotion(runData) {
    const docIds = Array.isArray(runData?.document_ids) ? runData.document_ids : [];
    const primaryDocId = runData?.document_id || docIds[0] || state.selectedDocId || (state.attachedDocIds && state.attachedDocIds[0]) || null;
    if (!primaryDocId) return;
    try { openSidecar(); } catch (_) {}
    if (state.selectedDocId !== primaryDocId || !currentPdfDoc) {
      try {
        viewDocumentInSidecar(primaryDocId, { preserveTab: false, openIfCollapsed: true, pageNo: 1 });
      } catch (_) {}
    } else {
      try { switchSidecarTab("pdfViewerTab"); } catch (_) {}
    }
  }

  let isFeedAutoScrollPinned = true;
  if (messageFeed) {
    messageFeed.addEventListener("scroll", () => {
      const dist = messageFeed.scrollHeight - messageFeed.scrollTop - messageFeed.clientHeight;
      isFeedAutoScrollPinned = dist <= 120;
    }, { passive: true });
    messageFeed.addEventListener("wheel", (e) => {
      if (e.deltaY < 0) isFeedAutoScrollPinned = false;
    }, { passive: true });
  }

  function scrollFeedToBottomIfPinned(force = false) {
    if (!messageFeed) return;
    if (force) isFeedAutoScrollPinned = true;
    if (!isFeedAutoScrollPinned) return;
    requestAnimationFrame(() => {
      if (!messageFeed || (!force && !isFeedAutoScrollPinned)) return;
      messageFeed.scrollTo({ top: messageFeed.scrollHeight, behavior: "smooth" });
    });
  }

  function scrollAccordionIntoClearView(accEl) {
    if (!messageFeed || !accEl) return;
    requestAnimationFrame(() => {
      if (!messageFeed || !accEl.isConnected) return;
      const feedRect = messageFeed.getBoundingClientRect();
      const accRect = accEl.getBoundingClientRect();
      const desiredTop = Math.max(0, messageFeed.scrollTop + (accRect.top - feedRect.top) - 16);
      messageFeed.scrollTo({ top: desiredTop, behavior: "smooth" });
    });
  }

  function ensureInlineLiveStage(messageCard) {
    if (!messageCard || !window.ResearchDeskMotion || typeof window.ResearchDeskMotion.createInlineLiveMotionStage !== "function") {
      return null;
    }
    if (messageCard._inlineMotionStage) return messageCard._inlineMotionStage;
    let host = messageCard.querySelector(".inline-live-stage-host");
    if (!host) {
      const body = messageCard.querySelector(".thinking-traces-body");
      if (!body) return null;
      host = document.createElement("div");
      host.className = "inline-live-stage-host";
      body.insertBefore(host, body.firstChild);
    }
    const stage = window.ResearchDeskMotion.createInlineLiveMotionStage(host, {
      onReplayStart: (runData) => {
        ensurePdfSidecarReadyForMotion(runData);
        if (pdfAgentOverlay && typeof pdfAgentOverlay.clearLiveOverlays === "function") {
          pdfAgentOverlay.clearLiveOverlays();
        }
      },
      onReplayStep: async (step, idx, _total, allPages) => {
        if (!pdfAgentOverlay || typeof pdfAgentOverlay.playStep !== "function") return;
        // Multi-document run support: if this step targets a different PDF than currently loaded, switch sidecar first!
        if (step && step.pdfDocId) {
          const targetDoc = resolveTargetDocument(step.pdfDocId);
          if (targetDoc && targetDoc.id) {
            const targetUrl = catalogPdfUrl(targetDoc.id);
            if (currentPdfUrl !== targetUrl) {
              try {
                await viewDocumentInSidecar(targetDoc.id, {
                  preserveTab: false,
                  openIfCollapsed: true,
                  pageNo: step.pdfPage || 1,
                });
              } catch (_) {}
            }
          }
        }
        pdfAgentOverlay.playStep(step, {
          ensurePageRendered: (p) => ensurePdfPageRendered(p, pdfRenderJobCounter),
          resetBefore: idx === 0,
          allPages: Array.isArray(allPages) ? allPages : null,
        });
      },
      onReplayEnd: (runData, finalStep) => {
        if (pdfAgentOverlay && typeof pdfAgentOverlay.onReplayComplete === "function") {
          pdfAgentOverlay.onReplayComplete(runData, finalStep);
        }
      },
      onJumpToPdfPage: ({ page, docId, quote }) => {
        jumpToPdfPage(page || 1, docId || null, quote || null, {
          exactDocument: Boolean(docId),
        });
      },
      onLayoutChange: () => {
        scrollFeedToBottomIfPinned(false);
      },
      onOpenFullStudio: (runData) => openMotionStudioForRun(runData),
      onOpenFullTheatre: (runData) => openTheatreForRun(runData),
    });
    messageCard._inlineMotionStage = stage;
    const legacyStrip = messageCard.querySelector(".live-stage-strip");
    if (legacyStrip) legacyStrip.style.display = "none";
    return stage;
  }

  function attachMotionPlaybackButton(messageCard, runData) {
    if (!messageCard || !runData) return;
    messageCard._runData = runData;
    const btn = messageCard.querySelector(".thinking-motion-btn");
    if (!btn) return;
    btn.style.display = "inline-flex";
    if (!btn._motionBound) {
      btn._motionBound = true;
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const latest = messageCard._runData || runData;
        const acc = messageCard.querySelector(".thinking-accordion");
        const stage = ensureInlineLiveStage(messageCard);
        if (stage && acc) {
          const alreadyOpenAndPlaying = acc.classList.contains("open") && typeof stage.isReplaying === "function" && stage.isReplaying();
          if (alreadyOpenAndPlaying) {
            stage.stopReplay();
            return;
          }
          acc.classList.add("open");
          const meta = buildMotionSessionMeta(null, latest);
          const st = String(latest?.status || "").toLowerCase();
          if (st === "completed" || st === "failed" || st === "cancelled" || latest?.final_report || latest?.report) {
            stage.loadCompletedRun(latest, meta);
            stage.startReplay(0);
          } else {
            stage.onLiveRunUpdate(latest, meta);
          }
          // Scroll cleanly both immediately and right after the 260ms accordion expand finishes
          setTimeout(() => scrollAccordionIntoClearView(acc), 60);
          setTimeout(() => scrollAccordionIntoClearView(acc), 290);
        } else {
          openMotionStudioForRun(latest);
        }
      });
    }
  }

  function updateLiveStageStrip(messageCard, data, runIsDone = false) {
    if (!messageCard) return;
    const strip = messageCard.querySelector(".live-stage-strip");
    if (!strip) return;
    // Hide legacy 5-pill strip whenever the rich Inline Live Motion Stage is mounted (no duplicate bars!)
    if (runIsDone || messageCard._inlineMotionStage) {
      strip.style.display = "none";
      return;
    }
    strip.style.display = "grid";
    const info = (window.ResearchDeskMotion && typeof window.ResearchDeskMotion.resolveLiveStageIndex === "function")
      ? window.ResearchDeskMotion.resolveLiveStageIndex(data)
      : { index: 0 };
    const pills = strip.querySelectorAll(".live-stage-pill");
    pills.forEach((pill, idx) => {
      pill.classList.toggle("is-active", idx === info.index);
      pill.classList.toggle("is-done", idx < info.index);
    });
  }

  document.querySelectorAll("[data-workspace-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetView = btn.dataset.workspaceView || "research";
      const targetPane = btn.dataset.workspacePane || null;
      switchWorkspaceView(targetView, targetPane ? { pane: targetPane } : {});
    });
  });

  const amsToggleSidebarBtn = document.getElementById("amsToggleSidebarBtn");
  if (amsToggleSidebarBtn && toggleSidebarBtn) {
    amsToggleSidebarBtn.addEventListener("click", () => toggleSidebarBtn.click());
  }
  const theatreToggleSidebarBtn = document.getElementById("theatreToggleSidebarBtn");
  if (theatreToggleSidebarBtn && toggleSidebarBtn) {
    theatreToggleSidebarBtn.addEventListener("click", () => toggleSidebarBtn.click());
  }
  const rdmToggleSidebarBtn = document.getElementById("rdmToggleSidebarBtn");
  if (rdmToggleSidebarBtn && toggleSidebarBtn) {
    rdmToggleSidebarBtn.addEventListener("click", () => toggleSidebarBtn.click());
  }

  async function copyTextToClipboard(text) {
    const val = String(text || "");
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(val);
        return true;
      }
    } catch (_) {}
    try {
      const ta = document.createElement("textarea");
      ta.value = val;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch (_) {
      return false;
    }
  }

  function closeAllMoreDotsMenus() {
    document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
    document.querySelectorAll(".more-dots-btn.open").forEach(b => b.classList.remove("open"));
    document.querySelectorAll(".history-item.menu-open, .doc-item.menu-open").forEach(el => el.classList.remove("menu-open"));
  }

  // Close any open 3-dots menu when clicking outside
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".more-dots-wrap")) {
      closeAllMoreDotsMenus();
    }
  });

  // Tracking Active Polling & Timer Intervals (prevents memory leak & overlapping poll cycles)
  let activePollInterval = null;
  let activePollTimeout = null;
  let activeTimerInterval = null;
  let activeMessageCard = null;
  let pendingSubmission = null;
  let activePollEpoch = 0;
  let activePollAbortController = null;

  function clearActivePolling({ preserveFrame = false } = {}) {
    activePollEpoch += 1;
    if (activePollAbortController) {
      try { activePollAbortController.abort(); } catch (_) {}
      activePollAbortController = null;
    }
    if (activePollTimeout) {
      clearTimeout(activePollTimeout);
      activePollTimeout = null;
    }
    if (activePollInterval) {
      clearInterval(activePollInterval);
      activePollInterval = null;
    }
    if (activeLiveSidecarSync) {
      activeLiveSidecarSync.reset(null);
      activeLiveSidecarSync = null;
    }
    if (!preserveFrame && sharedMotionSession) {
      sharedMotionSession.resetEffects();
    }
  }

  function clearActiveTimer() {
    if (activeTimerInterval) {
      clearInterval(activeTimerInterval);
      activeTimerInterval = null;
    }
  }

  // ==================== 3-STATE SEND / STOP BUTTON ====================
  // Trạng thái: "idle" (chưa có gì) | "ready" (bắt đầu thực thi) | "running" (đang chạy)
  function setButtonState(btnState) {
    if (document.body) {
      document.body.classList.toggle("rd-busy-run", btnState === "running");
    }
    if (!sendBtn) return;
    const arrowIcon = sendBtn.querySelector(".btn-icon-arrow");
    const stopIcon = sendBtn.querySelector(".btn-icon-stop");
    sendBtn.classList.remove("ready", "active", "running");

    if (btnState === "running") {
      sendBtn.classList.add("running");
      sendBtn.disabled = false;
      sendBtn.title = "Dừng thực thi (Stop)";
      if (arrowIcon) arrowIcon.style.display = "none";
      if (stopIcon) stopIcon.style.display = "block";
    } else if (btnState === "ready") {
      sendBtn.classList.add("ready", "active");
      sendBtn.disabled = false;
      sendBtn.title = "Bắt đầu thực thi (Enter)";
      if (arrowIcon) arrowIcon.style.display = "block";
      if (stopIcon) stopIcon.style.display = "none";
    } else {
      // idle
      sendBtn.disabled = true;
      sendBtn.title = "Chưa có nội dung";
      if (arrowIcon) arrowIcon.style.display = "block";
      if (stopIcon) stopIcon.style.display = "none";
    }
  }

  async function requestRunCancellation(runId) {
    try {
      const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
      if (!response.ok) throw new Error("HTTP " + response.status);
    } catch (error) {
      console.warn("Không gửi được yêu cầu dừng run:", error);
    }
  }

  function handleSendBtnClick() {
    if (sendBtn && sendBtn.classList.contains("running")) {
      if (pendingSubmission) {
        pendingSubmission.cancelRequested = true;
      } else if (state.activeRunId) {
        void requestRunCancellation(state.activeRunId);
      }
      return;
    }
    submitQuery();
  }


  // Vietnamese Diacritics Removal for Smart Accent-Insensitive Search
  function removeDiacritics(str) {
    return (str || "")
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[đĐ]/g, "d")
      .toLowerCase()
      .trim();
  }

  // ==================== 1. LOAD CHAT SESSIONS / ĐOẠN CHAT ====================
  async function loadChatHistory() {
    try {
      const res = await fetch("/api/sessions");
      const data = await res.json();
      state.sessions = data.sessions || [];

      if (historyCountBadge) historyCountBadge.textContent = state.sessions.length;
      renderChatHistory();
    } catch (err) {
      console.error("Failed to load chat sessions:", err);
      if (chatHistoryList) {
        chatHistoryList.innerHTML = `<div class="doc-empty-state">Lỗi nạp lịch sử</div>`;
      }
    }
  }

  function classifySessionDateGroup(isoStr) {
    if (!isoStr) return "Cũ hơn";
    const parsed = new Date(isoStr);
    if (Number.isNaN(parsed.getTime())) return "Cũ hơn";
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const startOfItem = new Date(parsed.getFullYear(), parsed.getMonth(), parsed.getDate());
    const diffDays = Math.floor((startOfToday - startOfItem) / (1000 * 60 * 60 * 24));
    if (diffDays <= 0) return "Hôm nay";
    if (diffDays <= 7) return "7 ngày qua";
    return "Cũ hơn";
  }

  function renderChatHistory() {
    if (!chatHistoryList) return;
    if (!state.sessions.length) {
      chatHistoryList.innerHTML = `<div class="doc-empty-state">Chưa có lịch sử nghiên cứu</div>`;
      return;
    }

    const groupOrder = ["Hôm nay", "7 ngày qua", "Cũ hơn"];
    const grouped = new Map(groupOrder.map(label => [label, []]));
    state.sessions.forEach(sess => {
      const bucket = classifySessionDateGroup(sess.updated_at || sess.created_at);
      grouped.get(bucket).push(sess);
    });

    const renderSessionRow = (sess) => {
      const isSelected = state.activeSessionId === sess.id;
      const title = sess.title || "Cuộc trò chuyện";
      return `
        <div class="history-item ${isSelected ? 'active' : ''}" data-id="${sess.id}" title="${escapeHtml(title)}">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="history-item-icon">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
          </svg>
          <span class="history-title">${escapeHtml(title)}</span>
          <div class="more-dots-wrap">
            <button class="more-dots-btn history-more-btn" data-id="${sess.id}" title="Tùy chọn">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor">
                <circle cx="12" cy="5" r="2.2"></circle>
                <circle cx="12" cy="12" r="2.2"></circle>
                <circle cx="12" cy="19" r="2.2"></circle>
              </svg>
            </button>
            <div class="more-dots-menu">
              <button class="more-dots-menu-item history-rename-action" data-rename="${sess.id}">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path>
                  <path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"></path>
                </svg>
                <span>Đổi tên</span>
              </button>
              <button class="more-dots-menu-item history-del-action" data-del="${sess.id}">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="3 6 5 6 21 6"></polyline>
                  <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                </svg>
                <span>Xóa</span>
              </button>
            </div>
          </div>
        </div>
      `;
    };

    const htmlParts = [];
    for (const label of groupOrder) {
      const items = grouped.get(label);
      if (!items || !items.length) continue;
      htmlParts.push(`<div class="history-date-group-label">${label}</div>`);
      htmlParts.push(items.map(renderSessionRow).join(""));
    }
    chatHistoryList.innerHTML = htmlParts.join("");

    // Click to select session
    chatHistoryList.querySelectorAll(".history-item").forEach(item => {
      item.addEventListener("click", (e) => {
        if (e.target.closest(".more-dots-wrap")) return;
        const id = item.dataset.id;
        selectSession(id);
      });
    });

    // Toggle 3-dots menu on history item
    chatHistoryList.querySelectorAll(".history-more-btn").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const menu = btn.parentElement.querySelector(".more-dots-menu");
        const row = btn.closest(".history-item");
        const isOpen = menu.classList.contains("open");
        closeAllMoreDotsMenus();
        if (!isOpen) {
          menu.classList.add("open");
          btn.classList.add("open");
          if (row) row.classList.add("menu-open");
          // Flip menu upward if near bottom of chatHistoryList so it never clips
          if (chatHistoryList) {
            menu.style.top = "calc(100% + 4px)";
            menu.style.bottom = "auto";
            const rect = menu.getBoundingClientRect();
            const listRect = chatHistoryList.getBoundingClientRect();
            if (rect.bottom > listRect.bottom + 8 && rect.top - rect.height > listRect.top) {
              menu.style.top = "auto";
              menu.style.bottom = "calc(100% + 4px)";
            }
          }
        }
      });
    });

    // Rename chat session action
    chatHistoryList.querySelectorAll(".history-rename-action").forEach(btn => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        closeAllMoreDotsMenus();
        const id = btn.dataset.rename;
        const currentSess = state.sessions.find(s => s.id === id);
        const oldTitle = currentSess ? currentSess.title : "";
        const newTitle = prompt("Nhập tên mới cho đoạn chat:", oldTitle);
        if (newTitle !== null && newTitle.trim() && newTitle.trim() !== oldTitle) {
          await renameSession(id, newTitle.trim());
        }
      });
    });

    // Delete chat session action
    chatHistoryList.querySelectorAll(".history-del-action").forEach(btn => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        closeAllMoreDotsMenus();
        const id = btn.dataset.del;
        await deleteSession(id);
      });
    });
  }

  async function renameSession(sessionId, newTitle) {
    try {
      const res = await fetch(`/api/sessions/${sessionId}/rename`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: newTitle }),
      });
      if (res.ok) {
        const sess = state.sessions.find(s => s.id === sessionId);
        if (sess) sess.title = newTitle;
        invalidateSessionCache(sessionId);
        renderChatHistory();
      }
    } catch (err) {
      console.error("Failed to rename session:", err);
    }
  }

  async function deleteSession(sessionId) {
    clearActivePolling();
    invalidateSessionCache(sessionId);
    try {
      await fetch(`/api/sessions/${sessionId}`, { method: "DELETE" });
      const wasActive = state.activeSessionId === sessionId;
      state.sessions = state.sessions.filter(s => s.id !== sessionId);
      if (historyCountBadge) historyCountBadge.textContent = state.sessions.length;

      if (wasActive) {
        if (state.sessions.length > 0) {
          await selectSession(state.sessions[0].id);
        } else {
          localStorage.removeItem("researchdesk_active_session");
          resetToWelcomeScreen();
        }
      }
      renderChatHistory();
    } catch (err) {
      console.error("Failed to delete session:", err);
    }
  }

  async function clearAllHistory() {
    if (!state.sessions.length) return;
    if (!confirm(`Bạn có chắc chắn muốn xóa toàn bộ ${state.sessions.length} đoạn chat lịch sử nghiên cứu?`)) return;
    clearActivePolling();
    invalidateSessionCache();
    try {
      await fetch("/api/sessions", { method: "DELETE" });
      state.sessions = [];
      if (historyCountBadge) historyCountBadge.textContent = "0";
      localStorage.removeItem("researchdesk_active_session");
      resetToWelcomeScreen();
      renderChatHistory();
    } catch (err) {
      console.error("Failed to clear all history:", err);
    }
  }

  const historyMoreBtn = document.getElementById("historyMoreBtn");
  const historyDropdownMenu = document.getElementById("historyDropdownMenu");
  const docMoreBtn = document.getElementById("docMoreBtn");
  const docDropdownMenu = document.getElementById("docDropdownMenu");

  function closeAllSectionDropdowns() {
    if (historyDropdownMenu) historyDropdownMenu.classList.remove("open");
    if (docDropdownMenu) docDropdownMenu.classList.remove("open");
    if (historyMoreBtn) historyMoreBtn.classList.remove("active");
    if (docMoreBtn) docMoreBtn.classList.remove("active");
  }

  if (historyMoreBtn && historyDropdownMenu) {
    historyMoreBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = historyDropdownMenu.classList.contains("open");
      closeAllSectionDropdowns();
      if (!isOpen) {
        historyDropdownMenu.classList.add("open");
        historyMoreBtn.classList.add("active");
      }
    });
  }

  if (docMoreBtn && docDropdownMenu) {
    docMoreBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = docDropdownMenu.classList.contains("open");
      closeAllSectionDropdowns();
      if (!isOpen) {
        docDropdownMenu.classList.add("open");
        docMoreBtn.classList.add("active");
      }
    });
  }

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".dropdown-anchor")) {
      closeAllSectionDropdowns();
    }
  });

  if (clearAllHistoryBtn) {
    clearAllHistoryBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeAllSectionDropdowns();
      clearAllHistory();
    });
  }

  // Client-side LRU cache for completed sessions + cancellation tokens for instant, race-free session switching
  const sessionDetailCache = new Map();
  const SESSION_CACHE_MAX = 30;
  let activeSessionSwitchToken = 0;
  let activeSessionAbortController = null;

  function setCachedSessionDetail(sessionId, payload) {
    if (!sessionId || !payload || !Array.isArray(payload.runs)) return;
    const hasInFlightRun = payload.runs.some(r => r && (r.status === "processing" || r.status === "running"));
    if (hasInFlightRun) {
      sessionDetailCache.delete(sessionId);
      return;
    }
    if (sessionDetailCache.has(sessionId)) sessionDetailCache.delete(sessionId);
    sessionDetailCache.set(sessionId, payload);
    if (sessionDetailCache.size > SESSION_CACHE_MAX) {
      const oldestKey = sessionDetailCache.keys().next().value;
      if (oldestKey) sessionDetailCache.delete(oldestKey);
    }
  }

  function invalidateSessionCache(sessionId = null) {
    if (sessionId) {
      sessionDetailCache.delete(sessionId);
    } else {
      sessionDetailCache.clear();
    }
  }

  function applyDocumentSelectionState(docIds, { scrollSidebar = false } = {}) {
    const cleanIds = Array.from(new Set((docIds || []).filter(Boolean)));
    if (cleanIds.length > 0 && state.autoScout) {
      state.autoScout = false;
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.remove("active");
    }
    state.checkedDocIds.clear();
    cleanIds.forEach(id => state.checkedDocIds.add(id));
    state.selectedDocId = cleanIds.length > 0 ? cleanIds[0] : null;

    let firstSelectedEl = null;
    if (docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        const id = d.dataset.id;
        const isChecked = state.checkedDocIds.has(id);
        d.classList.toggle("selected", isChecked || state.selectedDocId === id);
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = isChecked;
        if (isChecked && !firstSelectedEl) firstSelectedEl = d;
      });
      if (scrollSidebar && firstSelectedEl && typeof firstSelectedEl.scrollIntoView === "function") {
        try {
          firstSelectedEl.scrollIntoView({ block: "nearest", behavior: "auto" });
        } catch (_) {}
      }
    }

    if (activeDocName) {
      if (state.selectedDocId) {
        const primaryDoc = state.documents.find(d => d.id === state.selectedDocId);
        if (primaryDoc) {
          activeDocName.textContent = state.checkedDocIds.size > 1
            ? `${primaryDoc.name} (+${state.checkedDocIds.size - 1})`
            : primaryDoc.name;
        }
      } else if (!state.autoScout) {
        activeDocName.textContent = "Chưa chọn tài liệu";
      }
    }
    updateDocDeleteUI();
  }

  function resolveSessionDocumentsAndPage(sessionObj, lastRun) {
    const rawCandidates = [];
    if (lastRun) {
      if (Array.isArray(lastRun.document_ids)) rawCandidates.push(...lastRun.document_ids);
      if (lastRun.document_id) rawCandidates.push(lastRun.document_id);
      if (Array.isArray(lastRun.evidence)) {
        for (const ev of lastRun.evidence) {
          if (ev && (ev.document_id || ev.doc_id)) rawCandidates.push(ev.document_id || ev.doc_id);
        }
      }
      if (Array.isArray(lastRun.citation_references)) {
        for (const ref of lastRun.citation_references) {
          if (ref && (ref.document_id || ref.doc_id)) rawCandidates.push(ref.document_id || ref.doc_id);
        }
      }
    }
    if (sessionObj && sessionObj.document_id) {
      rawCandidates.push(sessionObj.document_id);
    }

    const resolvedIds = [];
    const seen = new Set();
    for (const cand of rawCandidates) {
      const resolved = resolveTargetDocument(cand);
      if (resolved && resolved.id && !seen.has(resolved.id)) {
        seen.add(resolved.id);
        resolvedIds.push(resolved.id);
      }
    }

    let initialPage = 1;
    const primaryId = resolvedIds[0] || null;
    if (primaryId && lastRun && Array.isArray(lastRun.evidence)) {
      for (const ev of lastRun.evidence) {
        if (!ev) continue;
        const evDoc = resolveTargetDocument(ev.document_id || ev.doc_id || "");
        const p = parseInt(ev.page ?? ev.page_no, 10);
        if (Number.isSafeInteger(p) && p > 0 && (!evDoc || evDoc.id === primaryId)) {
          initialPage = p;
          break;
        }
      }
    }
    return { resolvedIds, primaryDocId: primaryId, initialPage };
  }

  let pendingSidecarSyncDocId = null;

  function syncSessionDocumentsAndPdf(sessionObj, lastRun) {
    const { resolvedIds, primaryDocId } = resolveSessionDocumentsAndPage(sessionObj, lastRun);
    applyDocumentSelectionState(resolvedIds, { scrollSidebar: true });

    if (primaryDocId) {
      if (activeWorkspaceView !== "research") {
        // Sidecar is hidden while viewing Diễn hoạt PDF / Sơ đồ Agent: preload PDF bytes without rendering hidden canvases!
        pendingSidecarSyncDocId = primaryDocId;
        preloadPdfDocument(catalogPdfUrl(primaryDocId));
      } else {
        pendingSidecarSyncDocId = null;
        viewDocumentInSidecar(primaryDocId, {
          preserveTab: true,
          openIfCollapsed: false,
          pageNo: 1,
        });
      }
      if (resolvedIds.length >= 2 && lastRun && Array.isArray(lastRun.evidence) && lastRun.evidence.length > 0) {
        syncSidecarHeaderFromEvidence(lastRun.evidence);
      }
    }
  }

  async function selectSession(sessionId) {
    const mySwitchToken = ++activeSessionSwitchToken;
    if (activeSessionAbortController) {
      try { activeSessionAbortController.abort(); } catch (_) {}
      activeSessionAbortController = null;
    }

    clearActivePolling();
    clearActiveTimer();
    cleanupEphemeralDemoDoc();
    state.activeSessionId = sessionId;
    localStorage.setItem("researchdesk_active_session", sessionId);

    if (chatHistoryList) {
      chatHistoryList.querySelectorAll(".history-item").forEach(el => {
        el.classList.toggle("active", el.dataset.id === sessionId);
      });
    }
    if (typeof isCompactViewport === "function" && isCompactViewport()) {
      closeSidebarDrawer();
    }

    // Optimistic 0ms feedback: immediately cancel stale PDF loads from the previous chat and align sidebar doc
    const sessionHint = state.sessions.find(s => s.id === sessionId) || null;
    if (sessionHint && sessionHint.document_id) {
      const hintDoc = resolveTargetDocument(sessionHint.document_id);
      if (hintDoc) {
        const hintUrl = catalogPdfUrl(hintDoc.id);
        applyDocumentSelectionState([hintDoc.id], { scrollSidebar: true });
        if (currentPdfUrl && currentPdfUrl !== hintUrl) {
          clearStalePdfCanvas(hintDoc.title || hintDoc.name || "Đang tải tài liệu...");
        }
        preloadPdfDocument(hintUrl);
      }
    }

    try {
      let data = sessionDetailCache.get(sessionId) || null;
      if (!data) {
        const controller = new AbortController();
        activeSessionAbortController = controller;
        const res = await fetch(`/api/sessions/${sessionId}`, { signal: controller.signal });
        if (mySwitchToken !== activeSessionSwitchToken) return;
        if (!res.ok) throw new Error("Session not found");
        data = await res.json();
        if (mySwitchToken !== activeSessionSwitchToken) return;
        setCachedSessionDetail(sessionId, data);
      } else {
        // Touch LRU entry so frequently visited sessions stay hot
        sessionDetailCache.delete(sessionId);
        sessionDetailCache.set(sessionId, data);
      }

      const runs = data.runs || [];
      const sessionMeta = data.session || sessionHint;

      if (welcomeHero) welcomeHero.style.display = "none";
      setChatReadingMode(true);

      if (runs.length === 0) {
        messageFeed.innerHTML = "";
        resetToWelcomeScreen();
        return;
      }

      // Render entire conversation into an off-DOM fragment in one paint (skipping redundant sidecar & smooth-scroll thrashing)
      const frag = document.createDocumentFragment();
      let activePollingSpec = null;

      for (let i = 0; i < runs.length; i++) {
        const run = runs[i];
        const userDiv = document.createElement("div");
        userDiv.className = "message-card user-message-card";
        userDiv.innerHTML = `
          <div class="user-query-row">
            <div class="user-query-bubble">${escapeHtml(run.question || "Nội dung câu hỏi")}</div>
          </div>
        `;
        frag.appendChild(userDiv);

        const messageCard = createAgentSkeleton();
        frag.appendChild(messageCard);

        const isLast = (i === runs.length - 1);
        if (isLast && (run.status === "processing" || run.status === "running")) {
          activePollingSpec = { run, messageCard };
        } else {
          renderFinalAnswer(messageCard, run, run.question, null, {
            syncSidecar: isLast,
            autoScroll: false,
          });
        }
      }

      if (mySwitchToken !== activeSessionSwitchToken) return;
      destroyInlineMotionStages();
      if (pdfAgentOverlay) {
        pdfAgentOverlay.clearCursor({ keepOverlays: false });
        if (typeof pdfAgentOverlay.hideLiveTheatreBar === "function") pdfAgentOverlay.hideLiveTheatreBar();
      }
      messageFeed.innerHTML = "";
      messageFeed.appendChild(frag);

      if (activePollingSpec) {
        const { run, messageCard } = activePollingSpec;
        state.activeRunId = run.id;
        activeMessageCard = messageCard;
        setButtonState("running");
        const startTime = performance.now();
        messageCard._startTime = startTime;
        messageCard._currentStepStartTime = startTime;
        messageCard._activeStepIdx = 0;
        messageCard._stepDurations = {};
        updateThinkingTraces(messageCard, run, startTime);
        clearActiveTimer();
        activeTimerInterval = setInterval(() => {
          const now = performance.now();
          const elapsed = ((now - startTime) / 1000).toFixed(1);
          const timerEls = messageCard.querySelectorAll(".live-timer, .live-body-timer");
          timerEls.forEach(el => {
            el.textContent = `${elapsed}s`;
          });
          const activeStepTimeEl = messageCard.querySelector(".thinking-node.active .node-time");
          if (activeStepTimeEl) {
            const stepStart = messageCard._currentStepStartTime || startTime;
            const stepElapsed = Math.max(0.1, (now - stepStart) / 1000).toFixed(1);
            activeStepTimeEl.textContent = `${stepElapsed}s`;
          }
        }, 100);
        pollRunStatus(run.id, messageCard, run.question, startTime, activeTimerInterval);
      } else {
        setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
      }

      const lastRun = runs[runs.length - 1];
      if (lastRun) {
        state.activeRunId = lastRun.id;
        syncSessionDocumentsAndPdf(sessionMeta, lastRun);
      }
      const sessionMotionMeta = buildMotionSessionMeta(sessionMeta, lastRun);
      if (sharedMotionSession && lastRun) {
        const lastRunLive = lastRun.status === "processing" || lastRun.status === "running" || lastRun.status === "queued";
        if (!activePollingSpec) {
          sharedMotionSession.beginRun({
            sessionId: sessionId,
            runId: lastRun.id,
            question: lastRun.question || "",
            documents: sessionMotionMeta.documents,
            isPolling: lastRunLive,
          });
          const restoredFrame = sharedMotionSession.ingestRun(lastRun, sessionMotionMeta, { isViewingOnly: !lastRunLive });
          if (
            restoredFrame &&
            (restoredFrame.hasHistoryGap || restoredFrame.hasPrefixEviction || restoredFrame.historyCoverage === "step_replay")
          ) {
            backfillPersistedMotionEvents(lastRun.id).catch(() => {});
          }
        }
      }
      if (pdfAgentOverlay) {
        pdfAgentOverlay.clearCursor();
      }
      state.activeSessionRuns = runs;
      if (motionWorkspaceV2Controller && typeof motionWorkspaceV2Controller.setSessionRuns === "function") {
        motionWorkspaceV2Controller.setSessionRuns(runs, lastRun?.id || null);
      }
      const syncMotionViews = () => {
        if (mySwitchToken !== activeSessionSwitchToken) return;
        if (agentMotionStudio) {
          agentMotionStudio.setSessionRuns(runs, sessionMotionMeta, {
            selectRunId: lastRun?.id || null,
          });
        }
        if (agentTheatre) {
          agentTheatre.setSessionRuns(runs, sessionMotionMeta, {
            selectRunId: lastRun?.id || null,
          });
        }
      };
      if (activeWorkspaceView === "research") {
        // Defer hidden motion/theatre storyboard compilation until after the chat response paints cleanly.
        setTimeout(syncMotionViews, 0);
      } else {
        syncMotionViews();
      }
      if (isMotionUiV2Enabled() && activeWorkspaceView !== "research" && sharedMotionSession && lastRun) {
        if (sharedPlaybackController && typeof sharedPlaybackController.pause === "function") {
          try { sharedPlaybackController.pause(); } catch (_) {}
        }
        const activeFrame = sharedMotionSession.getFrame();
        const isPdfPaneOpen = activeWorkspaceView === "theatre" && motionWorkspaceV2Controller?.getState?.().centerPane === "pdf";
        let willAutoReplaySwitchedSession = false;
        if (
          isPdfPaneOpen &&
          activeFrame &&
          !activeFrame.isLive &&
          activeFrame.allEventCount >= 2 &&
          sharedPlaybackController &&
          typeof sharedPlaybackController.seek === "function" &&
          typeof sharedPlaybackController.resume === "function"
        ) {
          sharedPlaybackController.seek(0);
          willAutoReplaySwitchedSession = true;
        }
        if (agentTheatre && activeWorkspaceView === "theatre") {
          agentTheatre.setVisible(isPdfPaneOpen);
        }
        if (willAutoReplaySwitchedSession && sharedPlaybackController) {
          sharedPlaybackController.resume();
        }
        if (
          agentMotionStudio &&
          activeWorkspaceView === "motion" &&
          motionWorkspaceV2Controller?.getState?.().mapMode === "classic" &&
          typeof agentMotionStudio.syncToFrame === "function"
        ) {
          agentMotionStudio.setVisible(true, { autoPlayIfReplay: false });
          agentMotionStudio.syncToFrame(activeFrame);
        }
      }

      // Snap immediately to the latest message without sluggish 500ms smooth-scroll delay
      messageFeed.scrollTop = messageFeed.scrollHeight;
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (mySwitchToken !== activeSessionSwitchToken) return;
      console.error("Failed to restore session details:", err);
      resetToWelcomeScreen();
    }
  }

  // Alias for legacy run selection if ever called
  async function selectRun(runId) {
    if (state.activeSessionId) {
      await selectSession(state.activeSessionId);
    }
  }

  function setChatReadingMode(active) {
    document.body.classList.toggle("reading-mode", Boolean(active));
    const mainCanvas = document.getElementById("mainCanvas");
    if (mainCanvas) mainCanvas.classList.toggle("reading-mode", Boolean(active));
  }

  function cleanupEphemeralDemoDoc() {
    if (!state.ephemeralDemoDocId) return;
    const demoId = state.ephemeralDemoDocId;
    state.ephemeralDemoDocId = null;
    state.isShowcaseDemoActive = false;
    state.documents = state.documents.filter(d => d.id !== demoId || !d._ephemeralDemo);
    if (docCount) docCount.textContent = state.documents.length;
    if (docCountBadge) docCountBadge.textContent = state.documents.length;
    renderDocuments();
  }

  function resetToWelcomeScreen() {
    activeSessionSwitchToken++;
    if (activeSessionAbortController) {
      try { activeSessionAbortController.abort(); } catch (_) {}
      activeSessionAbortController = null;
    }
    pendingSidecarPdfTarget = null;
    clearActivePolling();
    clearActiveTimer();
    destroyInlineMotionStages();
    cleanupEphemeralDemoDoc();
    messageFeed.innerHTML = "";
    if (welcomeHero) {
      messageFeed.appendChild(welcomeHero);
      welcomeHero.style.display = "flex";
    }
    if (messageFeed) messageFeed.scrollTop = 0;
    setChatReadingMode(false);
    state.activeRunId = null;
    state.activeSessionId = null;
    state.selectedDocId = null;
    state.checkedDocIds.clear();
    localStorage.removeItem("researchdesk_active_run");
    localStorage.removeItem("researchdesk_active_session");
    updateSidecarEvidence([]);
    
    // Uncheck all document checkboxes
    if (docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        d.classList.remove("selected");
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = false;
      });
    }
    if (activeDocName) {
      activeDocName.innerHTML = state.autoScout ? '<span style="color:#1d4ed8; font-weight:600">Auto-Scout (ArXiv Toàn Cầu)</span>' : 'Chưa chọn tài liệu';
    }
    updateDocDeleteUI();
    renderActiveScopeBar();
    state.activeSessionRuns = [];
    if (agentMotionStudio) agentMotionStudio.reset();
    if (agentTheatre) agentTheatre.reset();
    if (sharedMotionSession) {
      sharedMotionSession.beginRun({ sessionId: null, runId: null, isPolling: false });
    }
    if (motionWorkspaceV2Controller) {
      if (typeof motionWorkspaceV2Controller.setSessionRuns === "function") {
        motionWorkspaceV2Controller.setSessionRuns([], null);
      }
      if (typeof motionWorkspaceV2Controller.renderFrame === "function") {
        motionWorkspaceV2Controller.renderFrame(null);
      }
    }
    if (pdfAgentOverlay) {
      pdfAgentOverlay.clearCursor({ keepOverlays: false });
      if (typeof pdfAgentOverlay.hideLiveTheatreBar === "function") pdfAgentOverlay.hideLiveTheatreBar();
    }
    if (chatHistoryList) {
      chatHistoryList.querySelectorAll(".history-item").forEach(el => el.classList.remove("active"));
    }
    if (promptInput) {
      promptInput.value = "";
      promptInput.style.height = "48px";
      setButtonState("idle");
      promptInput.focus();
    }
  }

  let showcaseDemoCache = null;

  async function seedLiveSamplePdf(triggerBtn = null) {
    const btn = triggerBtn || document.getElementById("seedLiveSamplePdfBtn");
    const origHtml = btn ? btn.innerHTML : "";
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Đang nạp PDF mẫu...";
    }
    try {
      const res = await fetch("/api/documents/demo", { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.ephemeralDemoDocId = null;
      await loadDocuments();
      const targetDoc = (data.document && data.document.id)
        || (state.documents.find(d => d.id === "demo_vaswani_2017") || state.documents[0])?.id;
      if (targetDoc) {
        applyDocumentSelectionState([targetDoc], { scrollSidebar: true });
        if (!isCompactViewport()) {
          viewDocumentInSidecar(targetDoc, { preserveTab: false, openIfCollapsed: false, pageNo: 1 });
        }
      }
      showToast(
        "Đã nạp bài báo mẫu Vaswani (2017) vào Kho tài liệu — bạn có thể bấm gợi ý hoặc đặt câu hỏi AI thật ngay!",
        "success",
        3800
      );
      if (promptInput && !isPhoneViewport()) promptInput.focus();
    } catch (err) {
      console.warn("Seed sample PDF error:", err);
      showToast("Chưa thể nạp PDF mẫu: " + (err?.message || "Lỗi kết nối"), "error", 3400);
    } finally {
      if (btn) {
        btn.innerHTML = origHtml;
        btn.disabled = false;
      }
    }
  }

  async function launchInteractiveShowcaseDemo(triggerBtn = null) {
    const btn = triggerBtn || document.getElementById("launchShowcaseDemoBtn");
    const origHtml = btn ? btn.innerHTML : "";
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Đang mở Demo...";
    }
    try {
      let data = showcaseDemoCache;
      if (!data) {
        const res = await fetch("/api/demo/showcase", { cache: "no-store" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        data = await res.json();
        showcaseDemoCache = data;
      }

      const demoDoc = data.document;
      const demoSession = data.session;
      const demoRun = data.run;
      if (!demoDoc || !demoRun) throw new Error("Dữ liệu demo không hợp lệ");

      activeSessionSwitchToken++;
      clearActivePolling();
      clearActiveTimer();
      destroyInlineMotionStages();

      // Mount demo PDF transiently if not already persisted in real catalog
      const alreadyInCatalog = state.documents.some(d => d.id === demoDoc.id && !d._ephemeralDemo);
      if (!alreadyInCatalog) {
        state.documents = state.documents.filter(d => d.id !== demoDoc.id);
        state.documents.unshift({ ...demoDoc, _ephemeralDemo: true });
        state.ephemeralDemoDocId = demoDoc.id;
      } else {
        state.ephemeralDemoDocId = null;
      }
      state.isShowcaseDemoActive = true;
      state.activeSessionId = demoSession.id;
      state.activeRunId = demoRun.id;
      state.activeSessionRuns = [demoRun];
      applyDocumentSelectionState([demoDoc.id], { scrollSidebar: false });

      if (welcomeHero) welcomeHero.style.display = "none";
      setChatReadingMode(true);
      if (isCompactViewport()) closeSidebarDrawer();

      // Build Interactive Showcase Banner + Complete Demo Report Bubble
      const frag = document.createDocumentFragment();
      const banner = document.createElement("div");
      banner.className = "showcase-demo-banner";
      banner.id = "showcaseDemoBanner";
      banner.innerHTML = `
        <div class="showcase-banner-meta">
          <div class="showcase-banner-tag">
            <span class="showcase-banner-dot" aria-hidden="true"></span>
            <span>Chế độ Demo Tương Tác · $0 GPU &amp; 0 API</span>
          </div>
          <div class="showcase-banner-desc">
            Bài báo mẫu <strong>Vaswani et al. (2017)</strong> — 7 Agent · 2 vòng đối soát NLI · 5 trích dẫn PDF khớp tọa độ.
          </div>
        </div>
        <div class="showcase-banner-actions">
          <button type="button" class="showcase-act-btn primary" data-demo-act="theatre" title="Phát lại con trỏ 7 Agent lướt trên PDF &amp; khoanh công thức">
            ▶ Diễn hoạt PDF
          </button>
          <button type="button" class="showcase-act-btn" data-demo-act="motion" title="Mở Sơ đồ 7 Agent Orbital / S-Curve và phát lại chuyển giao">
            ✦ Sơ đồ 7 Agent
          </button>
          <button type="button" class="showcase-act-btn" data-demo-act="pdf" title="Mở bài báo PDF gốc ở trang 2 tại công thức Attention">
            Mở PDF gốc
          </button>
          <button type="button" class="showcase-act-btn ghost" data-demo-act="exit" title="Thoát Demo để tải PDF hoặc hỏi AI thật">
            ✕ Thoát Demo
          </button>
        </div>
      `;
      frag.appendChild(banner);

      const userDiv = document.createElement("div");
      userDiv.className = "message-card user-message-card";
      userDiv.innerHTML = `
        <div class="user-query-row">
          <div class="user-query-bubble">${escapeHtml(demoRun.question)}</div>
        </div>
      `;
      frag.appendChild(userDiv);

      const messageCard = createAgentSkeleton();
      frag.appendChild(messageCard);
      renderFinalAnswer(messageCard, demoRun, demoRun.question, demoRun.elapsed_seconds, {
        syncSidecar: true,
        autoScroll: false,
      });

      if (pdfAgentOverlay) {
        pdfAgentOverlay.clearCursor({ keepOverlays: false });
        if (typeof pdfAgentOverlay.hideLiveTheatreBar === "function") pdfAgentOverlay.hideLiveTheatreBar();
      }
      messageFeed.innerHTML = "";
      messageFeed.appendChild(frag);
      messageFeed.scrollTop = 0;

      // Wire Interactive Showcase Banner actions
      banner.querySelectorAll("[data-demo-act]").forEach(actBtn => {
        actBtn.addEventListener("click", () => {
          const act = actBtn.dataset.demoAct;
          if (act === "theatre") {
            switchWorkspaceView("theatre", { autoPlayIfReplay: true, pane: "pdf" });
            if (sharedPlaybackController && typeof sharedPlaybackController.seek === "function") {
              sharedPlaybackController.seek(0);
              if (typeof sharedPlaybackController.resume === "function") sharedPlaybackController.resume();
            }
          } else if (act === "motion") {
            switchWorkspaceView("motion", { autoPlayIfReplay: true, pane: "map" });
            if (sharedPlaybackController && typeof sharedPlaybackController.seek === "function") {
              sharedPlaybackController.seek(0);
              if (typeof sharedPlaybackController.resume === "function") sharedPlaybackController.resume();
            }
          } else if (act === "pdf") {
            const eqEv = (demoRun.evidence || [])[1] || (demoRun.evidence || [])[0];
            viewDocumentInSidecar(demoDoc.id, {
              preserveTab: false,
              openIfCollapsed: true,
              pageNo: eqEv?.page || 2,
              highlightQuote: eqEv?.quote || "",
              highlightRegions: eqEv ? pdfRegionsForEvidence(eqEv, eqEv.page || 2) : [],
            });
          } else if (act === "exit") {
            switchWorkspaceView("research");
            resetToWelcomeScreen();
          }
        });
      });

      // Feed Motion Studio, PDF Theatre & Right Sidecar PDF Viewer identically to real runs
      const sessionMotionMeta = buildMotionSessionMeta(demoSession, demoRun);
      preloadPdfDocument(catalogPdfUrl(demoDoc.id));
      if (sharedMotionSession) {
        sharedMotionSession.beginRun({
          sessionId: demoSession.id,
          runId: demoRun.id,
          question: demoRun.question,
          documents: sessionMotionMeta.documents,
          isPolling: false,
        });
        sharedMotionSession.ingestRun(demoRun, sessionMotionMeta, { isViewingOnly: true });
      }
      if (motionWorkspaceV2Controller && typeof motionWorkspaceV2Controller.setSessionRuns === "function") {
        motionWorkspaceV2Controller.setSessionRuns([demoRun], demoRun.id);
      }
      if (agentMotionStudio) {
        agentMotionStudio.setSessionRuns([demoRun], sessionMotionMeta, { selectRunId: demoRun.id });
      }
      if (agentTheatre) {
        agentTheatre.setSessionRuns([demoRun], sessionMotionMeta, { selectRunId: demoRun.id });
      }

      // Open Sidecar PDF Viewer cleanly on Desktop so user immediately sees Split-Screen Report + Highlighted PDF
      if (!isCompactViewport()) {
        const eqEv = (demoRun.evidence || [])[1] || (demoRun.evidence || [])[0];
        viewDocumentInSidecar(demoDoc.id, {
          preserveTab: false,
          openIfCollapsed: true,
          pageNo: eqEv?.page || 2,
          highlightQuote: eqEv?.quote || "",
          highlightRegions: eqEv ? pdfRegionsForEvidence(eqEv, eqEv.page || 2) : [],
        });
      }

      showToast("Đang ở chế độ Demo Tương Tác ($0) — bấm '▶ Diễn hoạt PDF' hoặc '✦ Sơ đồ 7 Agent' để xem chuyển động trực tiếp!", "info", 4200);
    } catch (err) {
      console.error("Failed to launch interactive showcase demo:", err);
      showToast("Chưa thể mở Demo tương tác: " + (err?.message || "Lỗi kết nối"), "error", 3600);
    } finally {
      if (btn) {
        btn.innerHTML = origHtml;
        btn.disabled = false;
      }
    }
  }

  window.launchResearchDeskDemo = launchInteractiveShowcaseDemo;
  const launchShowcaseDemoBtn = document.getElementById("launchShowcaseDemoBtn");
  if (launchShowcaseDemoBtn) {
    launchShowcaseDemoBtn.addEventListener("click", () => launchInteractiveShowcaseDemo(launchShowcaseDemoBtn));
  }
  const seedLiveSamplePdfBtn = document.getElementById("seedLiveSamplePdfBtn");
  if (seedLiveSamplePdfBtn) {
    seedLiveSamplePdfBtn.addEventListener("click", () => seedLiveSamplePdf(seedLiveSamplePdfBtn));
  }

  function formatRunTime(isoStr) {
    if (!isoStr) return "";
    try {
      const d = new Date(isoStr);
      const now = new Date();
      const diffMs = now - d;
      const diffMins = Math.floor(diffMs / (1000 * 60));
      const diffHours = Math.floor(diffMs / (1000 * 60 * 60));
      const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));

      if (diffMins < 5) return "Vừa xong";
      if (diffMins < 60) return `${diffMins} phút trước`;
      if (diffHours < 24) return `${diffHours} giờ trước`;
      if (diffDays === 1) return "Hôm qua";
      return `${d.getDate()}/${d.getMonth() + 1}`;
    } catch (e) {
      return "";
    }
  }

  // ==================== 3. LOAD DOCUMENTS ====================
  async function loadDocuments() {
    try {
      const res = await fetch("/api/documents");
      const data = await res.json();
      state.documents = data.documents || [];
      if (docCount) docCount.textContent = state.documents.length;
      if (docCountBadge) docCountBadge.textContent = state.documents.length;
      renderDocuments();
      if (state.documents.length > 0 && !state.selectedDocId && state.checkedDocIds.size === 0 && !state.autoScout) {
        selectDocument(state.documents[0].id, false);
      }
    } catch (err) {
      console.error("Failed to load documents:", err);
      docList.innerHTML = `<div class="doc-empty-state">Lỗi nạp kho tài liệu</div>`;
    }
  }

  function updateDocDeleteUI() {
    const count = state.checkedDocIds.size;
    if (delDocsCountBadge) {
      if (count > 0) {
        delDocsCountBadge.style.display = "inline";
        delDocsCountBadge.textContent = String(count);
      } else {
        delDocsCountBadge.style.display = "none";
      }
    }
    const dot = document.getElementById("docMoreDot");
    if (dot) {
      dot.style.display = count > 0 ? "block" : "none";
    }
    const label = document.getElementById("deleteDocsBtnLabel");
    if (label) {
      label.textContent = count > 0 ? `Xóa (${count}) tài liệu đã chọn` : "Xóa tài liệu đã chọn";
    }
    if (deleteDocsBtn) {
      deleteDocsBtn.classList.toggle("has-selection", count > 0 || state.docSelectMode);
      deleteDocsBtn.title = count > 0
        ? `Xóa ${count} tài liệu đã tích chọn`
        : "Chọn nhiều hoặc ít tài liệu để xóa";
    }
    if (docBulkBar) {
      docBulkBar.style.display = (state.docSelectMode || count > 1) ? "flex" : "none";
    }
    if (confirmBulkDelDocsBtn) {
      confirmBulkDelDocsBtn.textContent = count > 0 ? `Xóa (${count})` : "Xóa";
    }
    if (selectAllDocsChk) {
      selectAllDocsChk.checked = state.documents.length > 0 && count === state.documents.length;
    }
    renderActiveScopeBar();
  }

  function renderActiveScopeBar() {
    if (!activeScopeBar) return;
    if (state.autoScout) {
      activeScopeBar.innerHTML = `
        <span class="scope-pill scope-pill-scout" title="Agent 0 đang bật tự động tìm bài báo trên ArXiv &amp; CrossRef">
          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="10"></circle><line x1="2" y1="12" x2="22" y2="12"></line><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"></path></svg>
          <span class="scope-pill-label">Auto-Scout (ArXiv Toàn Cầu)</span>
          <button type="button" class="scope-pill-remove" data-remove-scout="1" title="Tắt Auto-Scout" aria-label="Tắt Auto-Scout">×</button>
        </span>
      `;
      const rmBtn = activeScopeBar.querySelector("[data-remove-scout]");
      if (rmBtn) rmBtn.addEventListener("click", () => toggleAutoScout(false));
      return;
    }

    const activeIds = Array.from(state.checkedDocIds || []);
    if (!activeIds.length && state.selectedDocId) {
      activeIds.push(state.selectedDocId);
    }

    const resolvedDocs = activeIds
      .map(id => state.documents.find(d => d.id === id))
      .filter(Boolean);

    if (!resolvedDocs.length) {
      activeScopeBar.innerHTML = `
        <span class="scope-pill-empty">
          <span>Chưa chọn tài liệu nghiên cứu</span>
          <button type="button" class="scope-quick-scout-btn" data-enable-scout="1">Bật Auto-Scout</button>
        </span>
      `;
      const enBtn = activeScopeBar.querySelector("[data-enable-scout]");
      if (enBtn) enBtn.addEventListener("click", () => toggleAutoScout(true));
      return;
    }

    const maxVisible = 3;
    const shown = resolvedDocs.slice(0, maxVisible);
    const overflowCount = resolvedDocs.length - shown.length;
    const pillsHtml = shown.map(doc => `
      <span class="scope-pill" title="${escapeHtml(doc.name || doc.title || doc.id)}">
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="flex-shrink:0; opacity:0.75;"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg>
        <span class="scope-pill-label">${escapeHtml(doc.name || doc.title || doc.id)}</span>
        <button type="button" class="scope-pill-remove" data-remove-doc="${escapeHtml(doc.id)}" title="Bỏ chọn tài liệu này" aria-label="Bỏ chọn">×</button>
      </span>
    `).join("");

    const overflowHtml = overflowCount > 0
      ? `<span class="scope-pill scope-pill-more" title="${escapeHtml(resolvedDocs.slice(maxVisible).map(d => d.name).join(', '))}">+${overflowCount} tài liệu khác</span>`
      : "";

    const compareBadge = resolvedDocs.length >= 2
      ? `<span class="scope-pill scope-pill-compare">So sánh ${resolvedDocs.length} bài</span>`
      : "";

    activeScopeBar.innerHTML = pillsHtml + overflowHtml + compareBadge;
    activeScopeBar.querySelectorAll("[data-remove-doc]").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const id = btn.dataset.removeDoc;
        if (id) toggleDocCheckbox(id, false, false);
      });
    });
  }

  function renderDocuments() {
    if (!docList) return;
    if (!state.documents.length) {
      docList.innerHTML = `
        <div class="doc-empty-state">
          <div>Kho tài liệu trống</div>
          <button type="button" class="sidebar-seed-demo-btn" id="sidebarSeedSampleBtn">
            + Nạp bài báo PDF mẫu
          </button>
        </div>
      `;
      const sbSeedBtn = document.getElementById("sidebarSeedSampleBtn");
      if (sbSeedBtn) {
        sbSeedBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          seedLiveSamplePdf(sbSeedBtn);
        });
      }
      if (activeDocName && !state.autoScout) activeDocName.textContent = "Chưa có tài liệu";
      state.checkedDocIds.clear();
      updateDocDeleteUI();
      return;
    }

    // Keep checkedDocIds only for existing documents
    const validIds = new Set(state.documents.map(d => d.id));
    Array.from(state.checkedDocIds).forEach(id => {
      if (!validIds.has(id)) state.checkedDocIds.delete(id);
    });

    docList.innerHTML = state.documents.map((doc) => {
      const isChecked = state.checkedDocIds.has(doc.id);
      const isSelected = state.selectedDocId === doc.id || isChecked;
      return `
        <div class="doc-item ${isSelected ? 'selected' : ''}" data-id="${doc.id}">
          <input type="checkbox" ${isChecked ? 'checked' : ''} title="Tích chọn tài liệu">
          <span class="doc-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</span>
          <div class="more-dots-wrap doc-more-dots-wrap">
            <button class="more-dots-btn doc-more-dots-btn" data-id="${doc.id}" title="Tùy chọn tài liệu" aria-label="Tùy chọn">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor">
                <circle cx="12" cy="5" r="2.2"></circle>
                <circle cx="12" cy="12" r="2.2"></circle>
                <circle cx="12" cy="19" r="2.2"></circle>
              </svg>
            </button>
            <div class="more-dots-menu doc-dots-menu">
              <button class="more-dots-menu-item doc-view-action" data-id="${doc.id}" title="Mở hiển thị tài liệu này">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
                  <circle cx="12" cy="12" r="3"></circle>
                </svg>
                <span>Xem tài liệu</span>
              </button>
              <button class="more-dots-menu-item doc-delete-action" data-id="${doc.id}" title="Xóa tài liệu khỏi kho" style="color: #ef4444;">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="3 6 5 6 21 6"></polyline>
                  <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                  <line x1="10" y1="11" x2="10" y2="17"></line>
                  <line x1="14" y1="11" x2="14" y2="17"></line>
                </svg>
                <span>Xóa</span>
              </button>
            </div>
          </div>
        </div>
      `;
    }).join("");

    if (!state.selectedDocId && activeDocName && !state.autoScout) {
      activeDocName.textContent = "Chưa chọn tài liệu";
    }

    docList.querySelectorAll(".doc-item").forEach(item => {
      const docId = item.dataset.id;
      const chk = item.querySelector("input[type='checkbox']");

      // Clicking the checkbox toggles multi-select
      if (chk) {
        chk.addEventListener("click", (e) => {
          e.stopPropagation();
          toggleDocCheckbox(docId, chk.checked);
        });
      }

      // Clicking the row: immediately select & display the file (nhấn phát là hiện file luôn)
      item.addEventListener("click", (e) => {
        if (e.target.closest(".doc-more-dots-wrap") || e.target.closest("input[type='checkbox']")) {
          return;
        }
        toggleDocCheckbox(docId, true, false);
        viewDocumentInSidecar(docId);
      });
    });

    // Toggle 3-dots menu on document item
    docList.querySelectorAll(".doc-more-dots-btn").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const menu = btn.parentElement.querySelector(".doc-dots-menu");
        const row = btn.closest(".doc-item");
        const isOpen = menu && menu.classList.contains("open");
        closeAllMoreDotsMenus();
        if (!isOpen && menu) {
          menu.classList.add("open");
          btn.classList.add("open");
          if (row) row.classList.add("menu-open");

          // Smart positioning to avoid clipping at the bottom of document list
          const rect = menu.getBoundingClientRect();
          const listRect = docList.getBoundingClientRect();
          if (rect.bottom > listRect.bottom + 15 && rect.top - rect.height > listRect.top) {
            menu.style.top = "auto";
            menu.style.bottom = "calc(100% + 2px)";
          } else {
            menu.style.top = "calc(100% + 2px)";
            menu.style.bottom = "auto";
          }
        }
      });
    });

    // Action: Xem tài liệu
    docList.querySelectorAll(".doc-view-action").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        closeAllMoreDotsMenus();
        const docId = btn.dataset.id;
        toggleDocCheckbox(docId, true, false);
        viewDocumentInSidecar(docId);
      });
    });

    // Action: Xóa tài liệu
    docList.querySelectorAll(".doc-delete-action").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        closeAllMoreDotsMenus();
        const docId = btn.dataset.id;
        deleteSingleDocument(docId);
      });
    });

    updateDocDeleteUI();
  }

  function toggleDocCheckbox(docId, isChecked, updatePdf = true) {
    if (state.autoScout && isChecked) {
      state.autoScout = false;
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.remove("active");
    }

    if (isChecked) {
      state.checkedDocIds.add(docId);
      state.selectedDocId = docId;
    } else {
      state.checkedDocIds.delete(docId);
      if (state.selectedDocId === docId) {
        const remaining = Array.from(state.checkedDocIds);
        state.selectedDocId = remaining.length > 0 ? remaining[remaining.length - 1] : null;
      }
    }

    if (docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        const id = d.dataset.id;
        const checked = state.checkedDocIds.has(id);
        d.classList.toggle("selected", checked || state.selectedDocId === id);
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = checked;
      });
    }

    if (state.selectedDocId) {
      const doc = state.documents.find(d => d.id === state.selectedDocId);
      if (doc) {
        if (activeDocName) {
          activeDocName.textContent = state.checkedDocIds.size > 1
            ? `${doc.name} (+${state.checkedDocIds.size - 1})`
            : doc.name;
        }
        if (updatePdf) {
          viewDocumentInSidecar(doc.id);
        }
      }
    } else if (activeDocName && !state.autoScout) {
      activeDocName.textContent = "Chưa chọn tài liệu";
    }

    updateDocDeleteUI();
  }

  function selectDocument(docId, updatePdf = true) {
    if (state.autoScout) {
      state.autoScout = false;
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.remove("active");
    }
    state.checkedDocIds.clear();
    if (docId) {
      state.checkedDocIds.add(docId);
      state.selectedDocId = docId;
    } else {
      state.selectedDocId = null;
    }
    if (docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        const match = d.dataset.id === docId;
        d.classList.toggle("selected", match);
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = match;
      });
    }
    const doc = state.documents.find(d => d.id === docId);
    if (doc) {
      if (activeDocName) activeDocName.textContent = doc.name;
      if (updatePdf) {
        viewDocumentInSidecar(doc.id);
      }
    }
    updateDocDeleteUI();
  }

  async function deleteSingleDocument(docId) {
    const doc = state.documents.find(d => d.id === docId);
    const docName = doc ? (doc.name || doc.title || docId) : docId;
    if (!confirm(`Bạn có chắc chắn muốn xóa tài liệu "${docName}" khỏi Kho Tài Liệu?`)) {
      return;
    }

    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      if (!res.ok) {
        await fetch("/api/documents/batch-delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ doc_ids: [docId] }),
        });
      }
      state.checkedDocIds.delete(docId);
      invalidatePdfCacheForDoc(docId);
      invalidateSessionCache();
      if (state.selectedDocId === docId) {
        state.selectedDocId = null;
        if (activeDocName && !state.autoScout) {
          activeDocName.textContent = "Chưa chọn tài liệu";
        }
        if (pdfFrame) {
          pdfFrame.src = "about:blank";
        }
        currentPdfDoc = null;
        currentPdfUrl = null;
        const pdfjsContainer = document.getElementById("pdfjsContainer");
        const pdfjsToolbar = document.getElementById("pdfjsToolbar");
        if (pdfjsContainer) pdfjsContainer.style.display = "none";
        if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
        const sidecarDocTitle = document.getElementById("sidecarDocTitle");
        if (sidecarDocTitle) {
          sidecarDocTitle.textContent = "Chưa có tài liệu được chọn";
        }
      }
      await loadDocuments();
      updateDocDeleteUI();
      showToast(`Đã xóa tài liệu "${docName}"`, "success");
    } catch (err) {
      console.error("Failed to delete document:", err);
      showToast("Không thể xóa tài liệu. Vui lòng thử lại!", "error");
    }
  }

  async function deleteCheckedDocuments() {
    const idsToDelete = Array.from(state.checkedDocIds);
    if (!idsToDelete.length) {
      // Toggle bulk selection bar so user can tick 1 or many documents
      state.docSelectMode = !state.docSelectMode;
      updateDocDeleteUI();
      return;
    }

    if (!confirm(`Bạn có chắc chắn muốn xóa ${idsToDelete.length} tài liệu đã chọn khỏi Kho Tài Liệu?`)) {
      return;
    }

    try {
      const res = await fetch("/api/documents/batch-delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: idsToDelete }),
      });
      if (!res.ok) {
        for (const id of idsToDelete) {
          await fetch(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
        }
      }
      state.checkedDocIds.clear();
      idsToDelete.forEach(id => invalidatePdfCacheForDoc(id));
      invalidateSessionCache();
      if (idsToDelete.includes(state.selectedDocId)) {
        state.selectedDocId = null;
      }
      state.docSelectMode = false;
      await loadDocuments();
      updateDocDeleteUI();
    } catch (err) {
      console.error("Failed to delete documents:", err);
    }
  }

  const toggleDocSelectModeBtn = document.getElementById("toggleDocSelectModeBtn");
  if (toggleDocSelectModeBtn) {
    toggleDocSelectModeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeAllSectionDropdowns();
      state.docSelectMode = !state.docSelectMode;
      updateDocDeleteUI();
      renderDocuments(state.documents);
    });
  }

  if (deleteDocsBtn) {
    deleteDocsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeAllSectionDropdowns();
      deleteCheckedDocuments();
    });
  }

  if (selectAllDocsChk) {
    selectAllDocsChk.addEventListener("change", () => {
      if (selectAllDocsChk.checked) {
        state.documents.forEach(d => state.checkedDocIds.add(d.id));
        if (!state.selectedDocId && state.documents.length > 0) {
          state.selectedDocId = state.documents[0].id;
        }
      } else {
        state.checkedDocIds.clear();
        state.selectedDocId = null;
      }
      renderDocuments();
    });
  }

  if (confirmBulkDelDocsBtn) {
    confirmBulkDelDocsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (state.checkedDocIds.size === 0) {
        showToast("Vui lòng tích chọn ít nhất 1 tài liệu để xóa.", "warn");
        return;
      }
      deleteCheckedDocuments();
    });
  }

  if (cancelBulkDelDocsBtn) {
    cancelBulkDelDocsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      state.checkedDocIds.clear();
      state.selectedDocId = null;
      state.docSelectMode = false;
      renderDocuments();
    });
  }

  // Auto-Scout Toggle Functionality (Agent 0 - Global ArXiv Discovery)
  function toggleAutoScout(forceState) {
    state.autoScout = typeof forceState === "boolean" ? forceState : !state.autoScout;

    if (state.autoScout) {
      // 1. Chuyển nút sang màu xanh nhẹ
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.add("active");

      // 2. Bỏ tích TẤT CẢ các bài báo trong kho
      state.selectedDocId = null;
      state.checkedDocIds.clear();
      if (docList) {
        docList.querySelectorAll(".doc-item").forEach(d => {
          d.classList.remove("selected");
          const chk = d.querySelector("input[type='checkbox']");
          if (chk) chk.checked = false;
        });
      }

      // 3. Cập nhật nhãn phạm vi trên thanh Canvas Header & Scope Bar
      if (activeDocName) {
        activeDocName.innerHTML = `<span style="color:#1d4ed8; font-weight:600">Auto-Scout (ArXiv Toàn Cầu)</span>`;
      }
    } else {
      // Tắt chế độ Auto-Scout
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.remove("active");
      if (activeDocName) {
        activeDocName.textContent = "Chưa chọn tài liệu";
      }
    }
    updateDocDeleteUI();
    renderActiveScopeBar();
  }

  if (autoScoutToggleBtn) {
    autoScoutToggleBtn.addEventListener("click", () => {
      toggleAutoScout();
    });
  }

  // Quick Search Filter with Diacritics Removal
  if (docSearchInput) {
    docSearchInput.addEventListener("input", () => {
      const term = removeDiacritics(docSearchInput.value);
      if (!docList) return;
      document.querySelectorAll(".doc-item").forEach(item => {
        const text = removeDiacritics(item.querySelector(".doc-name").textContent);
        item.style.display = text.includes(term) ? "flex" : "none";
      });
    });
  }

  // ==================== 4. SUBMIT QUERY ====================
  
  function getRecentChatHistory(maxTurns = 3) {
    const history = [];
    const cards = Array.from(document.querySelectorAll("#messageFeed .message-card"));
    for (const card of cards) {
      const userBubble = card.querySelector(".user-query-bubble");
      if (userBubble) {
        history.push({ role: "user", content: userBubble.textContent.trim() });
      }
      const ansBlock = card.querySelector(".direct-qa-view") || card.querySelector(".report-markdown-view");
      if (ansBlock) {
        history.push({ role: "assistant", content: ansBlock.textContent.slice(0, 250).trim() });
      }
    }
    return history.slice(-maxTurns * 2);
  }

  async function submitQuery(queryText) {
    if (sendBtn && sendBtn.classList.contains("running")) {
      console.warn("Một tác vụ đang được thực thi. Vui lòng đợi hoặc bấm nút Dừng màu đỏ trước khi gửi câu hỏi mới.");
      return;
    }
    const text = (queryText || promptInput.value || "").trim();
    if (!text) return;

    clearActivePolling();
    // Seamless transition from Interactive Showcase Demo ($0) -> Real Live AI Query:
    // Clear the ephemeral demo session & silently register the sample PDF in DB if the user kept it selected.
    if (state.isShowcaseDemoActive) {
      state.isShowcaseDemoActive = false;
      state.activeSessionId = null;
      state.activeRunId = null;
      const demoBanner = document.getElementById("showcaseDemoBanner");
      if (demoBanner) demoBanner.remove();
      messageFeed.innerHTML = "";
      if (state.ephemeralDemoDocId) {
        const demoId = state.ephemeralDemoDocId;
        const stillSelected = state.selectedDocId === demoId || state.checkedDocIds.has(demoId);
        if (stillSelected) {
          try {
            const seedRes = await fetch("/api/documents/demo", { method: "POST" });
            if (seedRes.ok) {
              state.ephemeralDemoDocId = null;
              state.documents.forEach(d => { if (d.id === demoId) delete d._ephemeralDemo; });
            }
          } catch (_) {}
        } else {
          cleanupEphemeralDemoDoc();
        }
      }
    }
    if (state.activeSessionId) invalidateSessionCache(state.activeSessionId);
    promptInput.value = "";
    promptInput.style.height = "48px";
    setButtonState("running");

    if (welcomeHero) welcomeHero.style.display = "none";
    setChatReadingMode(true);
    const userMsgCard = appendUserMessage(text);

    // KIỂM TRA KẾT NỐI MÔ HÌNH: Nếu người dùng chọn mô hình chưa kết nối (VD: Kaggle FN / Kaggle Max chưa kết nối)
    const hasUnconnectedModel = Array.from(document.querySelectorAll(".agent-model-select")).some(select => {
      const val = select.value || "";
      const selectedOpt = select.options[select.selectedIndex];
      const optText = selectedOpt ? selectedOpt.textContent : "";
      if (optText.includes("Chưa kết nối") || (selectedOpt && selectedOpt.dataset.connected === "false")) {
        return true;
      }
      if ((val.startsWith("kaggle") || val.startsWith("gpu")) && !state.isKaggleOnline) {
        return true;
      }
      if (val === "gemini" && !state.isGeminiOnline && !getStoredByokGeminiKey() && !state.cloudServerMode) {
        return true;
      }
      return false;
    });

    if (hasUnconnectedModel) {
      const errCard = document.createElement("div");
      errCard.className = "message-card";
      errCard.innerHTML = `
        <div class="agent-response-container">
          <div class="agent-output-block" style="padding: 14px 18px; border-left: 3px solid #ef4444; background: #fef2f2; border-radius: 8px;">
            <div style="font-size: 13.5px; color: #991b1b; font-weight: 500; line-height: 1.6;">
              Chưa kết nối được hãy kết nối lại.
            </div>
          </div>
        </div>
      `;
      messageFeed.appendChild(errCard);
      messageFeed.scrollTo({ top: messageFeed.scrollHeight, behavior: "smooth" });
      setButtonState("idle");
      return;
    }

    const checkedList = Array.from(state.checkedDocIds || []);
    const docIds = checkedList.length > 0 
      ? checkedList 
      : (state.selectedDocId ? [state.selectedDocId] : []);

    // KIỂM TRA ĐIỀU KIỆN BẮT BUỘC: Chưa chọn tài liệu VÀ Chưa bật Auto-Scout
    if (docIds.length === 0 && !state.autoScout) {
      const promptCard = document.createElement("div");
      promptCard.className = "message-card";
      promptCard.innerHTML = `
        <div class="agent-response-container">
          <div class="agent-output-block" style="padding: 16px 20px; border-left: 4px solid #2563eb; background: #f8fafc; border-radius: 8px;">
            <div style="font-size: 14px; color: #1e293b; line-height: 1.6; font-weight: 500;">
              ℹ️ Vui lòng <b>chọn một tài liệu</b> trong kho hoặc bật <b>Auto-Scout</b> để bắt đầu nghiên cứu.
            </div>
            <div style="font-size: 12.5px; color: #64748b; margin-top: 6px; line-height: 1.5;">
              • Tích chọn 1 hoặc nhiều tệp PDF nghiên cứu ở cột Kho Tài Liệu bên trái.<br>
              • Hoặc bật <b>Auto-Scout</b> để hệ thống tự động tìm bài báo trên ArXiv &amp; CrossRef.
            </div>
          </div>
        </div>
      `;
      messageFeed.appendChild(promptCard);
      messageFeed.scrollTo({ top: messageFeed.scrollHeight, behavior: "smooth" });
      setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
      return;
    }

    const isAutoScout = state.autoScout;
    const initialTask = isAutoScout ? "Agent 0 đang trinh sát ArXiv & CrossRef" : "Đang đọc hiểu tài liệu và đối soát";
    const messageCard = createAgentSkeleton(initialTask);
    activeMessageCard = messageCard;
    messageFeed.appendChild(messageCard);

    // Cuộn câu hỏi lên ngang tầm giữa màn hình (center) để nội dung bên dưới rộng rãi, không bị thanh chat che
    setTimeout(() => {
      if (userMsgCard) {
        userMsgCard.scrollIntoView({ behavior: "smooth", block: "center" });
      } else {
        messageCard.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }, 60);

    // Live Stopwatch Timer
    const startTime = performance.now();
    messageCard._startTime = startTime;
    messageCard._currentStepStartTime = startTime;
    messageCard._activeStepIdx = 0;
    messageCard._stepDurations = {};
    clearActiveTimer();
    const timerInterval = setInterval(() => {
      const now = performance.now();
      const elapsed = ((now - startTime) / 1000).toFixed(1);
      const timerEls = messageCard.querySelectorAll(".live-timer, .live-body-timer");
      timerEls.forEach(el => {
        el.textContent = `${elapsed}s`;
      });

      // Live update for the currently active step in timeline
      const activeStepTimeEl = messageCard.querySelector(".thinking-node.active .node-time");
      if (activeStepTimeEl) {
        const stepStart = messageCard._currentStepStartTime || startTime;
        const stepElapsed = Math.max(0.1, (now - stepStart) / 1000).toFixed(1);
        activeStepTimeEl.textContent = `${stepElapsed}s`;
      }
    }, 100);
    activeTimerInterval = timerInterval;

    const submission = { cancelRequested: false };
    pendingSubmission = submission;

    try {
      const selectedAgentModes = getSelectedAgentModes();
      const isCustomMix = isCustomAgentMix();
      const currentMode = isCustomMix ? "custom" : getCurrentSelectedMode();
      messageCard._submittedMode = currentMode;
      const payload = {
        query: text,
        document_ids: docIds,
        auto_scout: isAutoScout,
        mode: currentMode,
        model: isCustomMix ? null : currentMode,
        agent_modes: isCustomMix ? selectedAgentModes : null,
        max_iterations: state.maxReflectionLoops ?? 2,
        parallel_retrieval: true,
        comparison_plan: docIds.length >= 2,
        chat_history: getRecentChatHistory(3),
        session_id: state.activeSessionId || null,
      };
      if (Number.isInteger(state.tokenBudget) && state.tokenBudget > 0) {
        payload.token_budget = state.tokenBudget;
      }

      const res = await fetch("/api/runs", {
        method: "POST",
        headers: getApiHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        clearActiveTimer();
        if (res.status === 429) {
          let detailMsg = "Bạn đã hết lượt dùng thử miễn phí hôm nay. Hãy dán Gemini API Key cá nhân (BYOK) trong Cài đặt để tiếp tục.";
          try {
            const errBody = await res.json();
            if (errBody && errBody.detail) detailMsg = String(errBody.detail);
          } catch (_) {}
          showToast(detailMsg, "warn", 5500);
          throw new Error(detailMsg);
        }
        throw new Error("HTTP " + res.status);
      }
      const data = await res.json();
      if (data && data.quota_mode === "qwen_fallback") {
        showToast(
          data.quota_notice || "Đã hết lượt Gemini miễn phí hôm nay — đang dự phòng mượt bằng Qwen3-32B trên Modal L4.",
          "info",
          4800
        );
      }
      if (typeof refreshByokQuotaBadge === "function") {
        refreshByokQuotaBadge();
      }
      state.activeRunId = data.id;
      pendingSubmission = null;
      if (submission.cancelRequested) {
        await requestRunCancellation(data.id);
      }
      if (data.session_id) {
        state.activeSessionId = data.session_id;
        localStorage.setItem("researchdesk_active_session", data.session_id);
      }
      setButtonState("running");
      const liveRunStub = {
        id: data.id,
        session_id: data.session_id || state.activeSessionId || null,
        question: text,
        status: submission.cancelRequested ? "cancelled" : "queued",
        submission_state: "submitted",
        document_ids: docIds,
        reasoning_trace: [],
      };
      const liveMeta = buildMotionSessionMeta(null, { document_ids: docIds, session_id: data.session_id });
      if (sharedMotionSession) {
        sharedMotionSession.beginRun({
          sessionId: data.session_id || state.activeSessionId || null,
          runId: data.id,
          question: text,
          documents: liveMeta.documents,
          isPolling: !submission.cancelRequested,
        });
      }
      if (docIds && docIds.length > 0) {
        // Avoid racing default PDF load against pollRunStatus's sidecarSync controller (Section 09)
        const hasSidecarController = Boolean(
          pdfAgentOverlay &&
          window.ResearchDeskMotion &&
          typeof window.ResearchDeskMotion.createLiveSidecarSyncController === "function"
        );
        if (hasSidecarController) {
          try { openSidecar(); } catch (_) {}
        } else {
          ensurePdfSidecarReadyForMotion(liveRunStub);
        }
      }
      if (pdfAgentOverlay) pdfAgentOverlay.onLiveRunStart(liveRunStub);
      const inlineStage = ensureInlineLiveStage(messageCard);
      if (inlineStage) {
        inlineStage.onLiveRunStart(liveRunStub, liveMeta);
      }
      scrollFeedToBottomIfPinned(true);
      if (agentMotionStudio) {
        agentMotionStudio.onLiveRunUpdate(liveRunStub, liveMeta);
      }
      if (agentTheatre && typeof agentTheatre.onLiveRunStart === "function") {
        agentTheatre.onLiveRunStart(liveRunStub, liveMeta);
      }
      await loadChatHistory();

      pollRunStatus(data.id, messageCard, text, startTime, timerInterval);
    } catch (err) {
      clearActiveTimer();
      console.error("Submission failed:", err);
      updateAgentSkeletonError(messageCard, "Không thể kết nối đến máy chủ.");
      activeMessageCard = null;
      setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
    } finally {
      if (pendingSubmission === submission) pendingSubmission = null;
    }
  }

  function appendTimelineIncompleteNotice(messageCard) {
    if (!messageCard) return;
    const container = messageCard.querySelector(".agent-response-container");
    if (!container || container.querySelector(".timeline-incomplete-notice")) return;
    const note = document.createElement("div");
    note.className = "timeline-incomplete-notice";
    note.style.cssText = "margin-top:8px;padding:8px 12px;border-radius:8px;background:#fffbeb;border-left:3px solid #f59e0b;font-size:12px;color:#92400e;";
    note.textContent = "Kết quả đã hoàn tất theo hệ thống, nhưng dòng thời gian diễn hoạt chưa nhận đủ sự kiện cuối.";
    container.appendChild(note);
  }

  // ==================== 5. POLLING STATUS ====================
  function pollRunStatus(runId, messageCard, query, startTime, timerInterval) {
    const maxPolls = 900;
    let polls = 0;
    let consecutiveErrors = 0;
    let terminalGracePolls = 0;
    let isStopped = false;
    let hasFinalized = false;
    const initMotionApi = window.ResearchDeskMotion || {};
    const sidecarSync = (pdfAgentOverlay && typeof initMotionApi.createLiveSidecarSyncController === "function")
      ? initMotionApi.createLiveSidecarSyncController({
          resolveDocument: (ref) => resolveMotionDocumentStrict(ref, { allowUniqueNameFallback: true }),
          getMountedDocId: () => currentPdfDocId,
          getRenderJobId: () => pdfRenderJobCounter,
          isPageReady: (docId, pageNo) => {
            if (!docId || !currentPdfDocId || String(currentPdfDocId).toLowerCase() !== String(docId).toLowerCase()) {
              return false;
            }
            const p = Math.max(1, parseInt(pageNo, 10) || 1);
            const slot = pdfPageSlots.get(p);
            return Boolean(slot && slot.rendered && slot.wrapper && slot.wrapper.isConnected);
          },
          openDocument: async (docId, pageNo, _picked, cancelSignal = null) => {
            const desiredUrl = catalogPdfUrl(docId);
            window._rdLiveSwitchingUrl = desiredUrl;
            recordMotionUiMetric("pdfLoads", 1);
            try {
              return await viewDocumentInSidecar(docId, {
                preserveTab: false,
                openIfCollapsed: true,
                pageNo: pageNo || 1,
                isLiveSync: true,
                cancelSignal,
              });
            } finally {
              if (window._rdLiveSwitchingUrl === desiredUrl) window._rdLiveSwitchingUrl = null;
            }
          },
          onOverlayUpdate: (runObj, opts) => {
            pdfAgentOverlay.onLiveRunUpdate(runObj, {
              ensurePageRendered: (p) => ensurePdfPageRendered(p, pdfRenderJobCounter),
              ...opts,
            });
          },
        })
      : null;
    clearActivePolling();
    const pollEpoch = activePollEpoch;
    state.activeRunId = runId;
    const boundSessionId = state.activeSessionId || null;
    if (sharedMotionSession && sharedMotionSession.getPollingRunId() !== String(runId)) {
      sharedMotionSession.beginRun({
        sessionId: boundSessionId,
        runId,
        question: query || "",
        documents: buildMotionSessionMeta(null, { id: runId }).documents,
        isPolling: true,
      });
    }
    const sessionEpoch = sharedMotionSession ? sharedMotionSession.getEpoch() : 0;
    if (sidecarSync) sidecarSync.reset(runId);
    activeLiveSidecarSync = sidecarSync;
    setButtonState("running");

    function capturePollContext() {
      const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
      if (activePollAbortController) {
        try { activePollAbortController.abort(); } catch (_) {}
      }
      activePollAbortController = controller;
      return {
        epoch: pollEpoch,
        sessionEpoch,
        runId: String(runId),
        sessionId: boundSessionId,
        controller,
        signal: controller ? controller.signal : undefined,
      };
    }

    function isCurrent(ctx) {
      if (isStopped) return false;
      if (!ctx || ctx.epoch !== activePollEpoch) return false;
      if (state.activeRunId && String(state.activeRunId) !== ctx.runId) return false;
      if (ctx.sessionId && state.activeSessionId && String(state.activeSessionId) !== String(ctx.sessionId)) return false;
      return true;
    }

    async function finalizeOnce(ctx, data, pollMeta, liveOpts, pollDecision) {
      if (hasFinalized || !isCurrent(ctx)) return;
      hasFinalized = true;
      isStopped = true;
      if (timerInterval) clearInterval(timerInterval);
      clearActiveTimer();
      clearActivePolling({ preserveFrame: true });
      activeMessageCard = null;

      const lowStatus = String(data?.status || "").toLowerCase();
      const ansStatus = String(data?.answer_status || data?.result?.answer_status || "").toUpperCase();
      if (ansStatus === "WAITING_FOR_DOCUMENT" || lowStatus === "waiting_for_document") {
        updateThinkingTraces(messageCard, data, startTime, true);
        if (agentTheatre && typeof agentTheatre.onLiveRunUpdate === "function") {
          agentTheatre.onLiveRunUpdate(data, pollMeta, liveOpts);
        }
        updateAgentSkeletonError(
          messageCard,
          "Chưa có tài liệu được chọn. Vui lòng chọn hoặc tải lên ít nhất một tệp PDF ở thanh bên trái để tiếp tục nghiên cứu.",
          false
        );
        await loadChatHistory();
        updateGeminiUsageBadge();
        setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
        return;
      }

      if (lowStatus === "completed") {
        const finalElapsed = startTime ? ((performance.now() - startTime) / 1000).toFixed(1) : null;
        updateThinkingTraces(messageCard, data, startTime, true, finalElapsed);
        if ((data.document_ids || []).some(id => !state.documents.some(doc => doc.id === id))) {
          await loadDocuments();
          if (state.activeRunId && String(state.activeRunId) !== ctx.runId) return;
        }
        if (state.activeSessionId) invalidateSessionCache(state.activeSessionId);
        const finalMeta = buildMotionSessionMeta(null, data);
        if (agentTheatre) {
          if (typeof agentTheatre.onLiveRunUpdate === "function") {
            agentTheatre.onLiveRunUpdate(data, finalMeta, liveOpts);
          } else {
            agentTheatre.openRun(data, finalMeta);
          }
        }
        renderFinalAnswer(messageCard, data, query, finalElapsed, { animateReveal: true });
        if (pollDecision.timedOutAwaitingFinalMotion) {
          appendTimelineIncompleteNotice(messageCard);
        }
        await loadChatHistory();
        updateGeminiUsageBadge();
        setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
        return;
      }

      if (lowStatus === "failed" || lowStatus === "cancelled") {
        updateThinkingTraces(messageCard, data, startTime, true);
        if (agentTheatre && typeof agentTheatre.onLiveRunUpdate === "function") {
          agentTheatre.onLiveRunUpdate(data, pollMeta, liveOpts);
        }
        const baseErrMsg = lowStatus === "cancelled"
          ? "Đã dừng quá trình thực thi theo yêu cầu người dùng."
          : (data.error || "Quá trình nghiên cứu và đối soát tài liệu thất bại.");
        const errMsg = pollDecision.timedOutAwaitingFinalMotion
          ? `${baseErrMsg} (Timeline chưa nhận đủ sự kiện cuối.)`
          : baseErrMsg;
        updateAgentSkeletonError(messageCard, errMsg, lowStatus === "cancelled");
        await loadChatHistory();
        updateGeminiUsageBadge();
        setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
        return;
      }

      // Max polls timeout
      const finalElapsed = startTime ? ((performance.now() - startTime) / 1000).toFixed(1) : null;
      updateThinkingTraces(messageCard, data, startTime, true, finalElapsed);
      if (data && (data.final_report || data.answer)) {
        renderFinalAnswer(messageCard, data, query, finalElapsed);
      } else {
        updateAgentSkeletonError(messageCard, "Quá thời gian xử lý yêu cầu (timeout). Vui lòng thử lại hoặc giảm độ phức tạp truy vấn.");
      }
      await loadChatHistory();
      updateGeminiUsageBadge();
      setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
    }

    async function pollStep() {
      if (isStopped || pollEpoch !== activePollEpoch) return;
      const ctx = capturePollContext();
      if (!isCurrent(ctx)) return;
      polls++;
      let lastPollRttMs = 0;
      const reqStart = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
      try {
        const fetchOpts = ctx.signal ? { signal: ctx.signal } : undefined;
        const res = await fetch(`/api/runs/${runId}`, fetchOpts);
        if (!isCurrent(ctx)) return;
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        if (!isCurrent(ctx)) return;
        if (data && data.id && String(data.id) !== ctx.runId) return;
        const reqEnd = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
        lastPollRttMs = Math.max(0, reqEnd - reqStart);
        recordMotionUiMetric("pollLatencyMs", lastPollRttMs);
        consecutiveErrors = 0;

        const motionApi = window.ResearchDeskMotion || {};
        const pollDecision = typeof motionApi.evaluateLivePollCompletion === "function"
          ? motionApi.evaluateLivePollCompletion(data, { graceCount: terminalGracePolls, maxGracePolls: 6 })
          : (() => {
              const st = String(data?.status || "").toLowerCase();
              const isTerm = st === "completed" || st === "failed" || st === "cancelled";
              return {
                isTerminal: isTerm,
                hasMotionStream: Boolean(data?.live_progress),
                isConsistentTerminal: isTerm,
                awaitingFinalMotion: false,
                timedOutAwaitingFinalMotion: false,
                shouldStopPolling: isTerm,
              };
            })();
        const ansStatusUp = String(data?.answer_status || data?.result?.answer_status || "").toUpperCase();
        const isWaitingDoc = ansStatusUp === "WAITING_FOR_DOCUMENT" || String(data?.status || "").toLowerCase() === "waiting_for_document";
        if (isWaitingDoc) {
          pollDecision.shouldStopPolling = true;
          pollDecision.awaitingFinalMotion = false;
        }
        const liveOpts = {
          awaitingFinalMotion: Boolean(pollDecision.awaitingFinalMotion),
          timelineIncomplete: Boolean(pollDecision.timedOutAwaitingFinalMotion),
        };
        const pollMeta = buildMotionSessionMeta(null, data);
        if (sharedMotionSession) {
          liveOpts.frame = sharedMotionSession.ingestRun(data, pollMeta, {
            ...liveOpts,
            epoch: ctx.sessionEpoch,
            expectedRunId: ctx.runId,
          });
          if (liveOpts.frame && (liveOpts.frame.hasHistoryGap || liveOpts.frame.hasPrefixEviction)) {
            backfillPersistedMotionEvents(ctx.runId, { signal: ctx.signal }).catch(() => {});
          }
        }

        if (!pollDecision.shouldStopPolling) {
          updateThinkingTraces(messageCard, data, startTime);
          if (pollDecision.awaitingFinalMotion && messageCard) {
            const statusHintEl = messageCard.querySelector(".thinking-status-text, .live-status-text");
            if (statusHintEl) statusHintEl.textContent = "Đang đồng bộ lượt cuối...";
          }
        }
        const liveInlineStage = ensureInlineLiveStage(messageCard);
        if (liveInlineStage) {
          liveInlineStage.onLiveRunUpdate(data, pollMeta, liveOpts);
        }
        if (agentMotionStudio) {
          agentMotionStudio.onLiveRunUpdate(data, pollMeta, liveOpts);
        }
        if (agentTheatre && typeof agentTheatre.onLiveRunUpdate === "function" && !pollDecision.shouldStopPolling) {
          agentTheatre.onLiveRunUpdate(data, pollMeta, liveOpts);
        }
        if (pdfAgentOverlay) {
          if (sidecarSync && activeLiveSidecarSync === sidecarSync) {
            // Non-blocking: let pollRunStatus() keep polling for newer targets while PDF loads in background.
            // Errors are isolated from poll consecutiveErrors; newer targets or terminal run preempt stale loads.
            Promise.resolve(sidecarSync.sync(data, liveOpts)).catch((syncErr) => {
              console.warn("Live sidecar sync error:", syncErr);
            });
          } else if (!sidecarSync) {
            pdfAgentOverlay.onLiveRunUpdate(data, {
              ensurePageRendered: (p) => ensurePdfPageRendered(p, pdfRenderJobCounter),
              ...liveOpts,
            });
          }
        }

        if (pollDecision.awaitingFinalMotion) {
          terminalGracePolls += 1;
          setButtonState("running");
        } else if (pollDecision.shouldStopPolling || polls >= maxPolls) {
          await finalizeOnce(ctx, data, pollMeta, liveOpts, pollDecision);
          return;
        } else {
          setButtonState("running");
          if (polls % 10 === 0) {
            updateGeminiUsageBadge();
          }
        }
      } catch (e) {
        if (e && e.name === "AbortError") {
          return;
        }
        if (!isCurrent(ctx)) return;
        console.error("Polling error:", e);
        consecutiveErrors++;
        if (consecutiveErrors >= 10) {
          isStopped = true;
          if (timerInterval) clearInterval(timerInterval);
          clearActiveTimer();
          clearActivePolling();
          activeMessageCard = null;
          updateAgentSkeletonError(messageCard, "Mất kết nối với máy chủ khi đang theo dõi tiến trình (Network error).");
          setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
          return;
        }
      }

      if (isCurrent(ctx)) {
        const adaptiveDelay = lastPollRttMs > 320
          ? Math.min(1100, Math.max(720, Math.round(lastPollRttMs * 1.05)))
          : 450;
        const delay = consecutiveErrors > 0
          ? Math.min(1000 * Math.pow(1.5, consecutiveErrors), 5000)
          : (terminalGracePolls > 0 ? 180 : adaptiveDelay);
        activePollTimeout = setTimeout(pollStep, delay);
      }
    }

    activePollTimeout = setTimeout(pollStep, 100);
  }

  function appendUserMessage(text) {
    const div = document.createElement("div");
    div.className = "message-card user-message-card";
    div.innerHTML = `
      <div class="user-query-row">
        <div class="user-query-bubble">${escapeHtml(text)}</div>
      </div>
    `;
    messageFeed.appendChild(div);
    return div;
  }

  function createAgentSkeleton(initialTask = "Đang đọc hiểu tài liệu và đối soát") {
    const div = document.createElement("div");
    div.className = "message-card";
    div.innerHTML = `
      <div class="agent-response-container">
        <div class="thinking-accordion open">
          <div class="thinking-header">
            <div class="thinking-title">
              <span class="thinking-sparkle">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
                </svg>
              </span>
              <span class="thinking-label thinking-shimmer">Thinking</span>
              <span class="thinking-dots-anim"><span>.</span><span>.</span><span>.</span></span>
              <span class="thinking-timer live-timer">0.0s</span>
              <span class="thinking-task-sep">•</span>
              <span class="thinking-task-text live-task-text">${escapeHtml(initialTask)}</span>
            </div>
            <div class="thinking-header-right">
              <button type="button" class="thinking-motion-btn" data-action="open-motion-studio" title="Mở màn hình Điều phối Agent để xem các con trỏ thực thi" style="display:none;">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
                <span>Xem diễn hoạt</span>
              </button>
              <div class="thinking-chevron-wrap">
                <svg class="thinking-chevron" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="6 9 12 15 18 9"></polyline>
                </svg>
              </div>
            </div>
          </div>
          <div class="live-stage-strip" aria-label="Tiến độ 5 chặng điều phối trực tiếp">
            <span class="live-stage-pill is-active">Agent 0–1 • Truy hồi</span>
            <span class="live-stage-pill">Agent 2 • Đọc PDF</span>
            <span class="live-stage-pill">Agent 3 • Tổng hợp</span>
            <span class="live-stage-pill">Agent 4 • NLI</span>
            <span class="live-stage-pill">Agent 5 • Biên soạn</span>
          </div>
          <div class="thinking-collapsible-wrapper">
            <div class="thinking-body thinking-traces-body">
              <div class="inline-live-stage-host"></div>
              <div class="thinking-timeline thinking-traces-content">
                <div class="thinking-node active">
                  <div class="node-rail">
                    <span class="node-status-icon active" title="Đang thực thi">
                      <svg class="node-spinner" width="13" height="13" viewBox="0 0 24 24" fill="none">
                        <circle cx="12" cy="12" r="9" stroke="#e4e4e7" stroke-width="2.5"></circle>
                        <path d="M12 3a9 9 0 0 1 9 9" stroke="#18181b" stroke-width="2.5" stroke-linecap="round"></path>
                      </svg>
                    </span>
                  </div>
                  <div class="node-content">
                    <span class="node-badge">SUPERVISOR</span>
                    <span class="node-text">Đang phân rã câu hỏi theo các góc nhìn nghiên cứu...</span>
                  </div>
                  <div class="node-time live-step-timer">0.1s</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;

    const header = div.querySelector(".thinking-header");
    const acc = div.querySelector(".thinking-accordion");
    header.addEventListener("click", () => acc.classList.toggle("open"));
    return div;
  }

  function formatAgentBadge(rawBadge) {
    if (!rawBadge) return "SYSTEM";
    const s = String(rawBadge).toLowerCase().trim();
    if (s.includes("supervisor") || s.includes("plan")) return "SUPERVISOR";
    if (s.includes("scout")) return "SCOUT";
    if (s.includes("retrieval") || s.includes("retriever")) return "RETRIEVAL";
    if (s.includes("reader")) return "READER";
    if (s.includes("summarizer")) return "SUMMARIZER";
    if (s.includes("fact") || s.includes("check") || s.includes("nli")) return "FACT-CHECK";
    if (s.includes("writer")) return "WRITER";
    if (s.includes("critic")) return "CRITIC";
    return rawBadge.replace(/^(cpu_min_|cpumin_|cpu_max_|cpumax_|hybrid_|gemini_|gpu_ft_|gpu_max_|gpuft_|gpumax_|kaggle_fn_|kaggle_max_)/i, "").replace(/agent$/i, "").toUpperCase();
  }

  function formatActionText(rawAction) {
    if (!rawAction) return "Đang xử lý...";
    const text = String(rawAction).trim();
    const actionMap = {
      "agent_handoff": "Đã gửi yêu cầu bổ sung",
      "agent_handoff_received": "Đã nhận yêu cầu bổ sung",
      "bypass_discovery": "Bỏ qua trinh sát (tài liệu đã có sẵn trong kho)",
      "gpu_ft_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "gpu_ft_reading_completed": "Đọc hiểu cấu trúc văn bản & BBox hoàn tất",
      "gpu_ft_page_summary_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "gpu_ft_summarization_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "gpu_ft_fact_check_completed": "Thẩm định đối soát luận điểm hoàn tất",
      "gpu_ft_report_written": "Biên soạn báo cáo học thuật hoàn tất",
      "gpu_max_retrieval_completed": "Truy hồi đa tầng FTS5 + BM25 hoàn tất",
      "gpu_max_reading_completed": "Bóc tách layout PDF & bảng biểu hoàn tất",
      "gpu_max_page_summary_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "gpu_max_summarization_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "gpu_max_fact_check_completed": "Kiểm chứng MiniCheck NLI hoàn tất",
      "gpu_max_report_written": "Biên tập báo cáo chuẩn học thuật hoàn tất",
      "kaggle_fn_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "kaggle_fn_reading_completed": "Đọc hiểu cấu trúc văn bản & BBox hoàn tất",
      "kaggle_fn_summarization_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "kaggle_fn_fact_check_completed": "Thẩm định đối soát luận điểm hoàn tất",
      "kaggle_fn_report_written": "Biên soạn báo cáo học thuật hoàn tất",
      "kaggle_max_retrieval_completed": "Truy hồi đa tầng FTS5 + BM25 hoàn tất",
      "kaggle_max_reading_completed": "Bóc tách layout PDF & bảng biểu hoàn tất",
      "kaggle_max_summarization_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "kaggle_max_fact_check_completed": "Kiểm chứng MiniCheck NLI hoàn tất",
      "kaggle_max_report_written": "Biên tập báo cáo chuẩn học thuật hoàn tất",
      "cpu_min_agentic_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "cpu_min_reading_completed": "Đọc hiểu cấu trúc văn bản & BBox hoàn tất",
      "cpu_min_page_summary_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "cpu_min_fact_check_completed": "Thẩm định đối soát luận điểm hoàn tất",
      "cpu_min_report_written": "Biên soạn báo cáo học thuật hoàn tất",
      "cpu_max_agentic_retrieval_completed": "Truy hồi đa tầng FTS5 + BM25 hoàn tất",
      "cpu_max_reading_completed": "Bóc tách layout PDF & bảng biểu hoàn tất",
      "cpu_max_page_summary_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "cpu_max_fact_check_completed": "Kiểm chứng MiniCheck NLI hoàn tất",
      "cpu_max_report_written": "Biên tập báo cáo chuẩn học thuật hoàn tất",
      "gemini_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "gemini_reading_completed": "Đọc hiểu cấu trúc văn bản PDF hoàn tất",
      "gemini_summarization_completed": "Tổng hợp luận điểm khoa học & trích dẫn sâu hoàn tất",
      "gemini_fact_check_completed": "Thẩm định đối soát luận điểm & chống ảo giác hoàn tất",
      "gemini_report_written": "Biên soạn báo cáo khoa học hoàn tất",
      "hybrid_retrieval_completed": "Truy hồi tài liệu đa tầng hoàn tất",
      "hybrid_reading_completed": "Đọc hiểu cấu trúc văn bản hoàn tất",
      "hybrid_summarization_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "hybrid_fact_check_completed": "Kiểm chứng đối kháng NLI hoàn tất",
      "hybrid_report_written": "Biên soạn báo cáo học thuật hoàn tất"
    };
    const cleanKey = text.toLowerCase().replace(/\s+/g, "_");
    if (actionMap[cleanKey]) return actionMap[cleanKey];
    if (actionMap[text]) return actionMap[text];
    return text.replace(/_/g, " ");
  }

  function getNextActiveAgent(lastTrace) {
    if (!lastTrace) {
      return { badge: "SUPERVISOR", text: "Đang phân tích mục tiêu & phân rã câu hỏi nghiên cứu..." };
    }
    const action = String(lastTrace.action || "").toLowerCase();
    const agent = String(lastTrace.agent || lastTrace.node || "").toLowerCase();
    const s = `${action} ${agent}`;

    if ((action === "agent_handoff" || action === "agent_handoff_received") && lastTrace.recipient) {
      return { badge: formatAgentBadge(lastTrace.recipient), text: "Đang xử lý yêu cầu bổ sung..." };
    }
    if (s.includes("supervisor") || s.includes("phân tích mục tiêu") || s.includes("router")) {
      return { badge: "RETRIEVAL", text: "Đang truy hồi tài liệu khoa học đa tầng (FTS5 + BM25)..." };
    }
    if (s.includes("scout") || s.includes("trinh sát")) {
      return { badge: "RETRIEVAL", text: "Đang truy hồi tài liệu khoa học đa tầng (FTS5 + BM25)..." };
    }
    if (s.includes("retrieval") || s.includes("truy hồi")) {
      return { badge: "READER", text: "Đang đọc hiểu cấu trúc văn bản PDF, bảng biểu & BBox..." };
    }
    if (s.includes("reading") || s.includes("reader") || s.includes("đọc hiểu")) {
      return { badge: "SUMMARIZER", text: "Đang tổng hợp luận điểm khoa học & trích dẫn sâu..." };
    }
    if (s.includes("summariz") || s.includes("tổng hợp")) {
      return { badge: "FACT-CHECK", text: "Đang thẩm định đối soát luận điểm & kiểm chứng NLI..." };
    }
    if (s.includes("fact") || s.includes("check") || s.includes("thẩm định")) {
      return { badge: "WRITER", text: "Đang biên tập báo cáo khoa học theo chuẩn học thuật..." };
    }
    return null;
  }

  function isLowLevelTelemetryTrace(t) {
    if (!t || typeof t !== "object") return false;
    const raw = String(t.action || "").toLowerCase().trim();
    return (
      raw === "provider_token_usage" ||
      raw === "token_usage" ||
      raw === "llm_usage" ||
      raw === "worker_inference_telemetry" ||
      raw === "worker_inference" ||
      raw === "provider_inference" ||
      raw === "run_manifest" ||
      raw === "run_outcome" ||
      raw === "answer_figures" ||
      raw === "heartbeat" ||
      raw.endsWith("_token_usage")
    );
  }

  function computeRunDurationSeconds(data, finalElapsed = null) {
    if (finalElapsed !== null && finalElapsed !== undefined && String(finalElapsed).trim() !== "") {
      const n = Number(finalElapsed);
      if (Number.isFinite(n) && n > 0) return n.toFixed(1);
    }
    if (!data || typeof data !== "object") return null;
    const directCandidates = [
      data.duration_seconds,
      data.elapsed_seconds,
      data.total_seconds,
      data.run_manifest && data.run_manifest.duration_seconds,
      data.result && data.result.duration_seconds,
    ];
    for (const c of directCandidates) {
      const n = Number(c);
      if (Number.isFinite(n) && n > 0) return n.toFixed(1);
    }
    const traces = Array.isArray(data.reasoning_trace) ? data.reasoning_trace : [];
    const numericTimestamps = traces
      .map(t => Number(t && t.timestamp))
      .filter(ts => Number.isFinite(ts) && ts > 0);
    if (numericTimestamps.length >= 2) {
      const span = numericTimestamps[numericTimestamps.length - 1] - numericTimestamps[0];
      if (span >= 0.05 && span < 7200) return span.toFixed(1);
    }
    const startIso = data.created_at || data.started_at;
    const endIso = data.completed_at || data.updated_at;
    if (startIso && endIso) {
      const sMs = Date.parse(startIso);
      const eMs = Date.parse(endIso);
      if (Number.isFinite(sMs) && Number.isFinite(eMs) && eMs > sMs) {
        const secs = (eMs - sMs) / 1000;
        if (secs >= 0.05 && secs < 7200) return secs.toFixed(1);
      }
    }
    return null;
  }

  function updateThinkingTraces(messageCard, data, startTime = null, isCompleted = false, finalElapsed = null) {
    const traceBox = messageCard.querySelector(".thinking-traces-content");
    if (!traceBox) return;

    const rawTraces = data?.reasoning_trace ?? data?.data?.handoffs ?? [];
    const traces = Array.isArray(rawTraces) ? rawTraces : [];
    const runIsDone = isCompleted || (data && (data.status === "completed" || data.status === "failed" || data.status === "cancelled"));
    const now = performance.now();
    const baseStart = startTime || messageCard._startTime || now;
    if (!messageCard._startTime && startTime) {
      messageCard._startTime = startTime;
    }

    if (messageCard._prevTraceCount === undefined) {
      messageCard._prevTraceCount = 0;
      messageCard._currentStepStartTime = baseStart;
    }

    if (traces.length > messageCard._prevTraceCount) {
      messageCard._prevTraceCount = traces.length;
      messageCard._currentStepStartTime = now;
    }

    // 1. Filter noisy low-level telemetry & collapse consecutive identical (badge, action) rows
    const groupedRows = [];
    traces.forEach((t, idx) => {
      if (isLowLevelTelemetryTrace(t)) return;
      const rawAction = String(t.action || "Đang xử lý...");
      const handoffMessage = (rawAction === "agent_handoff" || rawAction === "agent_handoff_received")
        ? (t.message || data?.events?.[idx]?.message) : null;
      const action = handoffMessage || formatActionText(rawAction);
      let badge = "SUPERVISOR";

      if (rawAction.includes("Phân tích") || rawAction.includes("mục tiêu") || t.stage === "Thought") {
        badge = "SUPERVISOR";
      } else if (rawAction.includes("Truy hồi") || rawAction.includes("FTS5") || rawAction.includes("STORM") || t.stage === "Action") {
        badge = "RETRIEVAL";
      } else if (rawAction.includes("PyMuPDF") || rawAction.includes("BBox") || t.stage === "Observation") {
        badge = "READER";
      } else if (rawAction.includes("vòng tự sửa sai") || rawAction.includes("bù khuyết") || rawAction.includes("Critic") || t.stage === "Reflection") {
        badge = "INNER CRITIC";
      } else if (rawAction.includes("Đối soát") || rawAction.includes("Adversarial") || rawAction.includes("NLI")) {
        badge = "CROSS-NLI";
      } else if (rawAction.includes("Ký duyệt") || rawAction.includes("báo cáo") || t.stage === "Decision") {
        badge = "WRITER";
      } else if (t.agent) {
        badge = formatAgentBadge(t.agent);
      }

      let stepSecs = 0.1;
      if (typeof t.duration === "number" && Number.isFinite(t.duration)) {
        stepSecs = Math.max(0.1, t.duration);
      } else if (typeof t.duration === "string") {
        const parsed = parseFloat(t.duration);
        if (Number.isFinite(parsed)) stepSecs = Math.max(0.1, parsed);
      } else if (t.timestamp && idx > 0 && traces[idx - 1].timestamp) {
        const diff = Number(t.timestamp) - Number(traces[idx - 1].timestamp);
        if (Number.isFinite(diff) && diff > 0) stepSecs = Math.max(0.1, diff);
      }

      const prev = groupedRows[groupedRows.length - 1];
      if (prev && prev.badge === badge && prev.action === action) {
        prev.count += 1;
        prev.totalSecs += stepSecs;
      } else {
        groupedRows.push({ badge, action, count: 1, totalSecs: stepSecs });
      }
    });

    let html = "";
    groupedRows.forEach((row) => {
      const durationStr = `${row.totalSecs.toFixed(1)}s`;
      const repeatHtml = row.count > 1 ? `<span class="node-repeat-badge">×${row.count}</span>` : "";
      html += `
        <div class="thinking-node completed">
          <div class="node-rail">
            <span class="node-status-icon completed" title="Hoàn tất">
              <svg class="node-check" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#18181b" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="20 6 9 17 4 12"></polyline>
              </svg>
            </span>
          </div>
          <div class="node-content">
            <span class="node-badge">${escapeHtml(row.badge)}</span>
            <span class="node-text" title="${escapeHtml(row.action)}">${escapeHtml(row.action)}</span>
            ${repeatHtml}
          </div>
          <div class="node-time">${escapeHtml(durationStr)}</div>
        </div>
      `;
    });

    // 2. If the run is STILL PROCESSING, append the NEXT CURRENTLY RUNNING agent!
    if (!runIsDone) {
      const lastTrace = traces.length > 0 ? traces[traces.length - 1] : null;
      const nextActive = getNextActiveAgent(lastTrace);

      if (nextActive) {
        const stepStart = messageCard._currentStepStartTime || baseStart;
        const activeElapsed = Math.max(0.1, (now - stepStart) / 1000).toFixed(1);

        html += `
          <div class="thinking-node active">
            <div class="node-rail">
              <span class="node-status-icon active" title="Đang thực thi">
                <svg class="node-spinner" width="13" height="13" viewBox="0 0 24 24" fill="none">
                  <circle cx="12" cy="12" r="9" stroke="#e4e4e7" stroke-width="2.5"></circle>
                  <path d="M12 3a9 9 0 0 1 9 9" stroke="#18181b" stroke-width="2.5" stroke-linecap="round"></path>
                </svg>
              </span>
            </div>
            <div class="node-content">
              <span class="node-badge">${escapeHtml(nextActive.badge)}</span>
              <span class="node-text">${escapeHtml(nextActive.text)}</span>
            </div>
            <div class="node-time">${activeElapsed}s</div>
          </div>
        `;

        const taskText = messageCard.querySelector(".live-task-text");
        if (taskText) {
          taskText.textContent = nextActive.text;
        }
      }
    }

    traceBox.innerHTML = html;
    attachMotionPlaybackButton(messageCard, data);
    updateLiveStageStrip(messageCard, data, runIsDone);
  }

  function stopAllThinkingSpinners() {
    document.querySelectorAll(".thinking-node.active").forEach(node => {
      node.remove();
    });
    document.querySelectorAll(".thinking-accordion").forEach(acc => {
      const sparkle = acc.querySelector(".thinking-sparkle");
      if (sparkle) {
        sparkle.classList.add("completed");
        const svg = sparkle.querySelector("svg");
        if (svg) svg.style.animation = "none";
      }
      const dots = acc.querySelector(".thinking-dots-anim");
      if (dots) {
        dots.style.display = "none";
      }
      const shimmer = acc.querySelector(".thinking-shimmer");
      if (shimmer) {
        shimmer.classList.remove("thinking-shimmer");
        shimmer.classList.add("thinking-label-completed");
      }
    });
  }

  function updateAgentSkeletonError(messageCard, errorMsg, isCancelled = false) {
    if (!messageCard) return;
    const acc = messageCard.querySelector(".thinking-accordion");
    if (acc) {
      acc.classList.remove("open");
      const titleDiv = acc.querySelector(".thinking-title");
      if (titleDiv) {
        const timerEl = acc.querySelector(".live-timer");
        const elapsed = timerEl ? timerEl.textContent : "";
        const label = isCancelled ? "Đã dừng" : "Lỗi thực thi";
        titleDiv.innerHTML = `
          <span class="thinking-sparkle ${isCancelled ? 'cancelled' : 'failed'}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="10"></circle>
              <line x1="15" y1="9" x2="9" y2="15"></line>
              <line x1="9" y1="9" x2="15" y2="15"></line>
            </svg>
          </span>
          <span class="thinking-label-completed">${label}</span>
          ${elapsed ? `<span class="thinking-timer">${elapsed}</span>` : ""}
          <span class="thinking-task-sep">•</span>
          <span class="thinking-task-text">${escapeHtml(errorMsg)}</span>
        `;
      }
      const activeNode = acc.querySelector(".thinking-node.active");
      if (activeNode) {
        activeNode.remove();
      }
      const dots = acc.querySelector(".thinking-dots-anim");
      if (dots) dots.style.display = "none";
      const sparkle = acc.querySelector(".thinking-sparkle");
      if (sparkle) {
        sparkle.classList.add("completed");
        const svg = sparkle.querySelector("svg");
        if (svg) svg.style.animation = "none";
      }
    }

    const container = messageCard.querySelector(".agent-response-container");
    if (container) {
      let statusBox = container.querySelector(".agent-status-box");
      if (!statusBox) {
        statusBox = document.createElement("div");
        statusBox.className = "agent-status-box agent-output-block";
        statusBox.style.marginTop = "10px";
        container.appendChild(statusBox);
      }
      statusBox.innerHTML = `
        <div class="direct-qa-view" style="padding: 12px 16px; background: ${isCancelled ? '#f8fafc' : '#fef2f2'}; border-left: 3px solid ${isCancelled ? '#94a3b8' : '#ef4444'}; border-radius: 8px;">
          <p class="text-sm ${isCancelled ? 'text-neutral-500' : 'text-red-700'}" style="margin: 0; font-size: 13px; font-weight: 500;">${escapeHtml(errorMsg)}</p>
        </div>
      `;
    }
  }

  // ==================== 6. RENDER FINAL ANSWER ====================
  function buildFigureBoxPayload(ref) {
    const box = ref?.figure_box || ref?.figureBox;
    if (!box || typeof box !== "object") return null;
    return {
      page: ref.page ?? ref.page_no,
      document_sha256: ref.document_sha256 || ref.sha256,
      occurrence_id: ref.occurrence_id,
      region_verified: ref.region_verified === true,
      label: ref.label || "Hình trích xuất",
      figure_id: ref.figure_id || "",
      ...box,
    };
  }

  function normalizeFigureCaptionText(raw) {
    return String(raw || "")
      .replace(/ﬁ/g, "fi")
      .replace(/ﬂ/g, "fl")
      .replace(/ﬀ/g, "ff")
      .replace(/ﬃ/g, "ffi")
      .replace(/ﬄ/g, "ffl")
      .replace(/þ/g, "+")
      .replace(/\(\s*\+\s*/g, "(+ ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function appendAnswerFigures(container, figures, options = {}) {
    if (!container || !Array.isArray(figures)) return;
    const singleDoc = Boolean(options && options.singleDoc);
    for (const ref of figures) {
      if (!ref || typeof ref.document_id !== "string" || !ref.document_id
          || /[/\\]/.test(ref.document_id) || /^\.{1,2}$/.test(ref.document_id)
          || !/^[\w-]+$/.test(ref.figure_id || "")
          || !Number.isSafeInteger(ref.page) || ref.page < 1) continue;
      const base = "/api/documents/" + encodeURIComponent(ref.document_id);
      const src = base + "/figures/" + encodeURIComponent(ref.figure_id);
      const cleanCaption = normalizeFigureCaptionText(ref.caption || ref.label || "");
      const figureBox = buildFigureBoxPayload(ref);
      const openFramedFigure = (ev) => {
        if (ev) {
          ev.preventDefault();
          ev.stopPropagation();
        }
        if (isMotionUiV2Enabled() && (activeWorkspaceView === "theatre" || activeWorkspaceView === "motion")) {
          jumpToEvidence({
            document_id: ref.document_id,
            catalog_id: ref.document_id,
            doc_name: ref.document_name || "",
            document_sha256: ref.document_sha256 || "",
            page: ref.page,
            figure_id: ref.figure_id,
            figure_box: figureBox,
            unit_type: "figure",
            origin_role: "reader",
            role: "reader",
            quote: cleanCaption,
          });
          return;
        }
        jumpToPdfPage(ref.page, ref.document_id, null, {
          exactDocument: true,
          sha256: ref.document_sha256,
          figureBox,
        });
      };

      const figure = document.createElement("figure");
      figure.className = "answer-figure";
      figure.dataset.page = String(ref.page);
      figure.dataset.figureId = String(ref.figure_id);

      const figHeader = document.createElement("div");
      figHeader.className = "answer-figure-header";
      const badge = document.createElement("span");
      badge.className = "answer-figure-badge";
      const figLabelText = (ref.label || "").trim();
      badge.textContent = figLabelText
        ? `✓ ${figLabelText} · Hình gốc đã đối chiếu (Trang ${ref.page})`
        : `✓ Hình gốc đã đối chiếu · Trang ${ref.page}`;
      figHeader.append(badge);
      figure.append(figHeader);

      const img = document.createElement("img");
      img.alt = cleanCaption || "Hình trích từ tài liệu";
      img.title = "Nhấn để mở trang PDF gốc và đóng khung vùng ảnh này";
      img.loading = "lazy";
      img.addEventListener("click", openFramedFigure);
      img.addEventListener("error", () => {
        img.hidden = true;
        const message = document.createElement("span");
        message.textContent = "Không tải được hình gốc.";
        figure.prepend(message);
      }, { once: true });
      img.src = src;

      const caption = document.createElement("figcaption");
      if (cleanCaption) {
        const titleSpan = document.createElement("span");
        titleSpan.textContent = cleanCaption;
        caption.append(titleSpan);
      }
      const locateLink = document.createElement("a");
      locateLink.href = base + "/file#page=" + ref.page;
      locateLink.className = "figure-locate-link";
      locateLink.title = "Nhấn để mở trang PDF gốc với khung viền nổi bật quanh ảnh";
      locateLink.textContent = singleDoc
        ? ("Đóng khung trên PDF · Trang " + ref.page)
        : ("Đóng khung trên PDF · " + (ref.document_name || "PDF") + " (Trang " + ref.page + ")");
      locateLink.addEventListener("click", openFramedFigure);
      caption.append(locateLink);

      const extLink = document.createElement("a");
      extLink.href = base + "/file#page=" + ref.page;
      extLink.target = "_blank";
      extLink.rel = "noopener noreferrer";
      extLink.className = "figure-ext-link";
      extLink.title = "Mở file PDF trong tab mới";
      extLink.textContent = "↗";
      caption.append(extLink);

      figure.append(img, caption);
      container.append(figure);
    }
  }

  function renderFinalAnswer(messageCard, data, query, finalElapsed = null, options = {}) {
    if (!messageCard) return;
    const syncSidecar = options?.syncSidecar !== false;
    const autoScroll = options?.autoScroll !== false;
    const container = messageCard.querySelector(".agent-response-container");
    if (!container) return;
    const rawEvidence = data?.result?.evidence ?? data?.evidence ?? data?.evidence_spans;
    const evidence = Array.isArray(rawEvidence) ? rawEvidence : [];
    const figures = data?.result?.figures ?? data?.figures ?? [];
    const citations = readCitationReferences(data, evidence, figures);
    const singleDoc = isSingleDocumentMode(data, citations, evidence);

    try {
      const acc = messageCard.querySelector(".thinking-accordion");
      if (acc) {
        acc.classList.remove("open");
        try { updateThinkingTraces(messageCard, data, null, true, finalElapsed); } catch (e) {}
        const titleDiv = acc.querySelector(".thinking-title");
        if (titleDiv) {
          const durationSec = computeRunDurationSeconds(data, finalElapsed);
          const timeStr = durationSec ? `${durationSec}s` : "";
          const runMode = resolveRunExecutionMode(data, messageCard);
          const modeLabel = MODE_LABELS[runMode] || (runMode ? runMode.toUpperCase() : "");
          const modeSuffix = modeLabel ? ` • <strong>${modeLabel}</strong>` : "";
          const labelHtml = timeStr
            ? `<span class="thinking-label-completed">Thought for</span><span class="thinking-timer">${timeStr}</span>`
            : `<span class="thinking-label-completed">Quá trình suy luận</span>`;
          titleDiv.innerHTML = `
            <span class="thinking-sparkle completed">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="20 6 9 17 4 12"></polyline>
              </svg>
            </span>
            ${labelHtml}
            <span class="thinking-task-sep">•</span>
            <span class="thinking-task-text">Đã hoàn tất xử lý và đối soát${modeSuffix}</span>
          `;
        }
      }

      const report = (data && (data.report || data.final_report || (data.result && data.result.report))) || "";
      if (syncSidecar) {
        try { updateSidecarEvidence(evidence, figures); } catch (e) { console.warn("updateSidecarEvidence:", e); }
        if (report) {
          const reportPane = document.getElementById("sidecarReportPane");
          if (reportPane) {
            try {
              const rawSidecar = report
                .split("<!-- DUAL_REPORT_SPLIT -->")[0]
                .replace(/^###\s*Câu trả lời Trực tiếp\s*$/gim, "")
                .replace(/^>\s*\*\*Câu trả lời (?:trực tiếp|Trực tiếp):\*\*\s*/gim, "")
                .trim();
              const cleanReportForSidecar = singleDoc ? stripSingleDocFilenameCitations(rawSidecar) : rawSidecar;
              reportPane.innerHTML = `
                <div class="sidecar-report-content report-markdown-view">
                  ${renderMarkdown(cleanReportForSidecar, citations, { singleDoc })}
                </div>
              `;
              appendAnswerFigures(reportPane.firstElementChild, figures, { singleDoc });
            } catch (e) { console.warn("sidecarReportPane render:", e); }
          }
        }
      }

      // 1. Extract the clean conversational AI answer (never dump raw dual-report chrome, repeated titles, or audit ledger)
      const rawReportClean = (report || "").replace(/<!--\s*DUAL_REPORT_SPLIT\s*-->[\s\S]*$/i, "").trim();

      // Detect leading verification/confidence notice & 5-state verification status for a sleek top callout banner
      let confidenceNotice = "";
      let reportWithoutNotice = rawReportClean;
      const confMatch = reportWithoutNotice.match(
        /^(?:>\s*)?(?:\*\*)?(?:Độ\s+tin\s+cậy\s+thấp|Low\s+confidence|Mâu\s+thuẫn\s+với\s+nguồn|Contradicted|Bằng\s+chứng\s+một\s+phần|Partial\s+Evidence|Chưa\s+đủ\s+bằng\s+chứng|Insufficient\s+Evidence|Kiểm\s+chứng\s+thất\s+bại|Verification\s+Failed)\.?(?:\*\*)?[^\n]*\s*\n+/i
      );
      if (confMatch) {
        confidenceNotice = confMatch[0].replace(/^>\s*/, "").replace(/\*\*/g, "").trim();
        reportWithoutNotice = reportWithoutNotice.slice(confMatch[0].length).trim();
      }
      const statusMatch = reportWithoutNotice.match(
        />\s*\*\*(?:Trạng thái Thẩm định|Verification Status):\*\*\s*\[`?([A-Z_]+)`?\]/i
      );
      const nliConfMatch = reportWithoutNotice.match(
        />\s*\*\*(?:Độ tin cậy đối soát \(NLI\)|NLI Verification Confidence):\*\*\s*`?(\d{1,3})%`?(?:\s*\*?\(([^)\n*]+)\)\*?)?/i
      );
      let nliConfPct = nliConfMatch ? Number(nliConfMatch[1]) : null;
      let nliConfDetail = nliConfMatch && nliConfMatch[2] ? nliConfMatch[2].trim() : "";
      if (nliConfPct === null || Number.isNaN(nliConfPct)) {
        const rawMean = data?.nli_confidence_mean ?? data?.result?.nli_confidence_mean ?? data?.written_report_data?.nli_confidence_mean;
        if (typeof rawMean === "number" && Number.isFinite(rawMean) && rawMean > 0 && rawMean <= 1) {
          nliConfPct = Math.round(rawMean * 100);
        } else {
          const vClaims = Array.isArray(data?.verified_claims) ? data.verified_claims : (Array.isArray(data?.result?.verified_claims) ? data.result.verified_claims : []);
          const probs = [];
          for (const vc of vClaims) {
            if (!vc || typeof vc !== "object") continue;
            if (typeof vc.confidence === "number" && Number.isFinite(vc.confidence) && vc.confidence > 0 && vc.confidence <= 1) {
              probs.push(vc.confidence);
            } else {
              const mp = String(vc.rationale || vc.reason || "").match(/\bp\s*=\s*(0\.\d+|1(?:\.0+)?)\b/);
              if (mp) probs.push(Number(mp[1]));
            }
          }
          if (probs.length > 0) {
            nliConfPct = Math.round((probs.reduce((a, b) => a + b, 0) / probs.length) * 100);
            nliConfDetail = `trung bình trên ${probs.length} luận điểm đã xác minh`;
          }
        }
      }
      const isEnglishReport = /^#\s+Research Report:/im.test(reportWithoutNotice) || />\s*\*\*Verification Status:\*\*/i.test(reportWithoutNotice);
      const explicitVerifStatus = String((data && (data.verification_status || (data.result && data.result.verification_status))) || "").toUpperCase();
      const reportStatusCode = (explicitVerifStatus || (statusMatch ? statusMatch[1] : ((data && data.answer_status) || ""))).toUpperCase();

      let mainAnswer = "";
      const sec1Match = reportWithoutNotice.match(
        /##\s*1\.\s*(?:Nội\s*dung\s*Trả\s*lời(?:\s*&\s*Luận\s*điểm\s*Đã\s*Xác\s*minh)?|Luận\s*điểm\s*Đã\s*Xác\s*minh|Verified\s*Answer(?:\s*&\s*Key\s*Findings)?|Verified\s*Findings|Tóm\s*tắt\s*Tổng\s*quan|Executive\s*Summary)[^\n]*\n([\s\S]*?)(?=\n##\s*[2-9]\.|\n#\s+[A-ZÀ-ỸĐ0-9]|\n<!--|$)/i
      );
      const directAnsMatch = reportWithoutNotice.match(
        /(?:>\s*\*\*Câu trả lời Trực tiếp:\*\*|###\s*Câu trả lời Trực tiếp)[\s\*]*([\s\S]*?)(?=\n---|##\s*1|$)/i
      );

      if (sec1Match && sec1Match[1].trim() && !sec1Match[1].includes("Thông tin nghiên cứu học thuật xác thực liên quan đến: tóm tắt.")) {
        mainAnswer = sec1Match[1].trim();
      } else if (directAnsMatch && directAnsMatch[1].trim()) {
        mainAnswer = directAnsMatch[1].trim();
      } else if (reportWithoutNotice) {
        // Figure reports or custom single-section answers: strip repeated report title, raw status line, and trailing reference bibliography
        const stripped = reportWithoutNotice
          .replace(/^#\s+(?:Báo cáo Nghiên cứu|Research Report|Thông báo Hệ thống|System Notice)[^\n]*\n+/i, "")
          .replace(/^>\s*\*\*(?:Trạng thái Thẩm định|Verification Status|Trạng thái|Status):\*\*[^\n]*\n+/im, "")
          .replace(/^>\s*\*\*(?:Độ tin cậy đối soát \(NLI\)|NLI Verification Confidence):\*\*[^\n]*\n+/im, "")
          .replace(/^-{3,}\s*\n+/m, "")
          .replace(/\n+(?:###?\s*(?:Nguồn trích dẫn PDF|PDF Evidence References|2\.\s*Danh mục Tài liệu Trích dẫn|2\.\s*Evidence References)[\s\S]*)$/i, "")
          .trim();
        mainAnswer = stripped || ((data && data.answer && data.answer.trim()) ? data.answer.trim() : "");
      }

      if (!mainAnswer && data && data.answer && data.answer.trim()) {
        mainAnswer = data.answer.trim();
      }
      if (!mainAnswer) {
        const claims = (data && data.verified_claims) || [];
        if (claims.length > 0) {
          mainAnswer = claims.map((c, i) => `${i + 1}. ${c.claim || c.text || c.evidence}`).join("\n\n");
        } else {
          mainAnswer = "Đã thẩm định và hoàn tất quy trình nghiên cứu.";
        }
      }

      // Format multi-claim flat walls of plain prose into a crisp lead paragraph + clean bullet list
      // (NEVER bulletize when lists, headings, blockquotes, code blocks, tables, or `$$` display equations exist)
      if (mainAnswer && !/^(?:\s*[-\*•]|\s*\d+\.\s|\s*#|\s*>|\s*```|\s*\||\s*\$\$)/m.test(mainAnswer) && !mainAnswer.includes("$$")) {
        const blocks = mainAnswer.split(/\n{2,}/).map(b => b.trim()).filter(Boolean);
        if (blocks.length >= 3) {
          mainAnswer = blocks[0] + "\n\n" + blocks.slice(1).map(b => `- ${b}`).join("\n");
        }
      }

      const nliInlineSuffix = (nliConfPct !== null && Number.isFinite(nliConfPct))
        ? (isEnglishReport
            ? ` (NLI verification confidence: ${nliConfPct}%)`
            : ` (Độ tin cậy đối soát NLI phần đã xác minh: ${nliConfPct}%)`)
        : "";
      let statusCalloutHtml = "";
      if (reportStatusCode === "CONTRADICTED" || reportStatusCode === "VERIFICATION_FAILED") {
        const defaultDanger = reportStatusCode === "CONTRADICTED"
          ? "Mâu thuẫn với nguồn: Một hoặc nhiều nhận định trong bản nháp mâu thuẫn với tài liệu gốc và đã bị loại khỏi kết quả xác minh."
          : "Kiểm chứng thất bại: Hệ thống không thể hoàn tất quá trình kiểm chứng hoặc đối chiếu trích dẫn.";
        const calloutText = (confidenceNotice || defaultDanger) + (reportStatusCode === "CONTRADICTED" ? nliInlineSuffix : "");
        statusCalloutHtml = `
          <div class="chat-status-callout callout-danger">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0; margin-top:1px;">
              <circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line>
            </svg>
            <span>${escapeHtml(calloutText)}</span>
          </div>
        `;
      } else if (confidenceNotice || reportStatusCode === "PARTIAL_EVIDENCE" || reportStatusCode === "INSUFFICIENT_EVIDENCE" || reportStatusCode === "NOT_FOUND_IN_DOCUMENT") {
        const defaultWarn = reportStatusCode === "PARTIAL_EVIDENCE"
          ? "Bằng chứng một phần: Một phần nội dung đã được xác minh kèm trích dẫn nguồn, nhưng vẫn còn khía cạnh chưa đủ bằng chứng."
          : "Bằng chứng trong tài liệu hiện tại chưa đủ để xác nhận toàn bộ câu trả lời.";
        const calloutText = (confidenceNotice || defaultWarn) + (reportStatusCode === "PARTIAL_EVIDENCE" ? nliInlineSuffix : "");
        statusCalloutHtml = `
          <div class="chat-status-callout callout-warn">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0; margin-top:1px;">
              <circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
            <span>${escapeHtml(calloutText)}</span>
          </div>
        `;
      } else if (reportStatusCode === "CLARIFICATION_NEEDED") {
        statusCalloutHtml = `
          <div class="chat-status-callout callout-info">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0; margin-top:1px;">
              <circle cx="12" cy="12" r="10"></circle><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"></path><line x1="12" y1="17" x2="12.01" y2="17"></line>
            </svg>
            <span>Cần làm rõ thêm phạm vi câu hỏi hoặc tài liệu mục tiêu.</span>
          </div>
        `;
      } else if (nliConfPct !== null && Number.isFinite(nliConfPct)) {
        const cls = nliConfPct >= 80 ? "callout-verified" : "callout-verified-mid";
        const detailPart = nliConfDetail ? ` (${escapeHtml(nliConfDetail)})` : "";
        const cautionPart = nliConfPct < 85
          ? (isEnglishReport ? " · Automated NLI check — verify cited pages for critical decisions." : " · Đối soát NLI tự động — nên kiểm tra lại trích dẫn trang gốc.")
          : "";
        const labelHtml = isEnglishReport
          ? `Verified · NLI Confidence <span class="chat-nli-pct-pill">${nliConfPct}%</span>${detailPart}${cautionPart}`
          : `Đã xác minh nguồn · Độ tin cậy đối soát (NLI) <span class="chat-nli-pct-pill">${nliConfPct}%</span>${detailPart}${cautionPart}`;
        statusCalloutHtml = `
          <div class="chat-status-callout ${cls}">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0; margin-top:2px;">
              <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline>
            </svg>
            <span>${labelHtml}</span>
          </div>
        `;
      }

      const displayAnswer = singleDoc ? stripSingleDocFilenameCitations(mainAnswer) : mainAnswer;
      const exportQuestion = (query || (data && data.question) || "Kết quả Nghiên cứu").trim();
      const exportMarkdownText = exportQuestion
        ? `# ${exportQuestion}\n\n${displayAnswer}`
        : displayAnswer;

      const card = document.createElement("div");
      card.className = "agent-output-block";
      card.innerHTML = `
        <!-- Chatbot AI Primary Answer -->
        <div class="chatbot-answer-container">
          ${statusCalloutHtml}
          <div class="chatbot-answer-body">
            ${renderMarkdown(displayAnswer, citations, { singleDoc })}
          </div>

          <!-- Chatbot Action Toolbar (Feedback, Reload, Copy, Export MD/PDF) -->
          <div class="chat-action-bar">
            <div class="chat-action-left">
              <button type="button" class="chat-act-btn btn-like" data-action="like" title="Đánh giá hữu ích" aria-label="Hữu ích">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path></svg>
              </button>
              <button type="button" class="chat-act-btn btn-dislike" data-action="dislike" title="Báo chưa chính xác" aria-label="Chưa chuẩn">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h3a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3"></path></svg>
              </button>
              <button type="button" class="chat-act-btn btn-reload" data-action="reload" title="Tạo lại câu trả lời" aria-label="Tạo lại câu trả lời">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"></polyline><polyline points="1 20 1 14 7 14"></polyline><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"></path></svg>
              </button>
              <span class="chat-action-divider" aria-hidden="true"></span>
              <button type="button" class="chat-act-pill btn-copy" data-action="copy" title="Sao chép câu trả lời" aria-label="Sao chép câu trả lời">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
                <span>Sao chép</span>
              </button>
            </div>
            <div class="chat-action-right">
              <button type="button" class="chat-act-pill btn-export-md" data-action="export-md" title="Tải kết quả dạng Markdown (.md)" aria-label="Tải Markdown">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line></svg>
                <span>.MD</span>
              </button>
              <button type="button" class="chat-act-pill btn-export-pdf" data-action="export-pdf" title="In / Xuất kết quả dạng PDF (.pdf)" aria-label="Xuất PDF">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9V2h12v7"></path><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"></path><rect x="6" y="14" width="12" height="8"></rect></svg>
                <span>.PDF</span>
              </button>
            </div>
          </div>
        </div>
      `;

      appendAnswerFigures(card.querySelector(".chatbot-answer-body"), figures, { singleDoc });

      // Like / Dislike feedback state persisted per runId
      const feedbackKey = `researchdesk_feedback_${(data && data.id) || query || "default"}`;
      const likeBtn = card.querySelector(".btn-like");
      const dislikeBtn = card.querySelector(".btn-dislike");
      const syncFeedbackButtons = (val) => {
        if (likeBtn) likeBtn.classList.toggle("active-like", val === "like");
        if (dislikeBtn) dislikeBtn.classList.toggle("active-dislike", val === "dislike");
      };
      try {
        syncFeedbackButtons(localStorage.getItem(feedbackKey) || "");
      } catch (_) {}

      if (likeBtn) {
        likeBtn.addEventListener("click", () => {
          const next = likeBtn.classList.contains("active-like") ? "" : "like";
          try {
            if (next) localStorage.setItem(feedbackKey, next);
            else localStorage.removeItem(feedbackKey);
          } catch (_) {}
          syncFeedbackButtons(next);
          submitRunFeedback(data && data.id, next);
          if (next) showToast("Cảm ơn đánh giá hữu ích của bạn!", "success", 2000);
        });
      }
      if (dislikeBtn) {
        dislikeBtn.addEventListener("click", () => {
          const next = dislikeBtn.classList.contains("active-dislike") ? "" : "dislike";
          try {
            if (next) localStorage.setItem(feedbackKey, next);
            else localStorage.removeItem(feedbackKey);
          } catch (_) {}
          syncFeedbackButtons(next);
          submitRunFeedback(data && data.id, next);
          if (next) showToast("Đã ghi nhận phản hồi để cải thiện độ chính xác.", "info", 2200);
        });
      }

      // Reload / regenerate button
      const reloadBtn = card.querySelector(".btn-reload");
      if (reloadBtn) {
        reloadBtn.addEventListener("click", () => {
          if (sendBtn && sendBtn.classList.contains("running")) {
            showToast("Đang xử lý một yêu cầu khác. Vui lòng đợi hoặc bấm Dừng trước.", "warn");
            return;
          }
          const retryQuery = (query || (data && data.question) || "").trim();
          if (!retryQuery) {
            showToast("Không tìm thấy câu hỏi gốc để chạy lại.", "warn");
            return;
          }
          showToast("Đang tạo lại câu trả lời...", "info", 1800);
          submitQuery(retryQuery);
        });
      }

      // Export Markdown button
      const exportMdBtn = card.querySelector(".btn-export-md");
      if (exportMdBtn) {
        exportMdBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const blob = new Blob([exportMarkdownText || report], { type: "text/markdown;charset=utf-8" });
          const link = document.createElement("a");
          link.href = URL.createObjectURL(blob);
          link.download = `ket_qua_nghien_cuu_${new Date().toISOString().slice(0, 10)}.md`;
          document.body.appendChild(link);
          link.click();
          document.body.removeChild(link);
          URL.revokeObjectURL(link.href);
          showToast("Đã tải xuống tệp Markdown (.md)", "success", 2000);
        });
      }

      // Export PDF button (Print layout with full KaTeX & Academic CSS)
      const exportPdfBtn = card.querySelector(".btn-export-pdf");
      if (exportPdfBtn) {
        exportPdfBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const bodyPane = card.querySelector(".chatbot-answer-body");
          const rawHtml = bodyPane ? bodyPane.innerHTML : "";
          const safeTitle = escapeHtml(exportQuestion || "Kết quả Nghiên cứu Khoa học");
          const sanitizedHtml = (typeof DOMPurify !== "undefined" && DOMPurify.sanitize)
            ? DOMPurify.sanitize(rawHtml, { FORBID_TAGS: ["script", "iframe", "object", "embed"] })
            : rawHtml.replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, "")
                     .replace(/<iframe\b[^<]*(?:(?!<\/iframe>)<[^<]*)*<\/iframe>/gi, "");

          const printWin = window.open("", "_blank", "width=880,height=920");
          if (printWin) {
            const printDate = new Date().toLocaleDateString("vi-VN", { year: "numeric", month: "long", day: "numeric" });
            printWin.document.write(`
              <!DOCTYPE html>
              <html lang="vi">
              <head>
                <meta charset="utf-8">
                <title>${safeTitle}</title>
                <link rel="preconnect" href="https://fonts.googleapis.com">
                <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
                <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=STIX+Two+Text:ital,wght@0,400..700;1,400..700&display=swap" rel="stylesheet">
                <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
                <style>
                  body {
                    font-family: "STIX Two Text", "Latin Modern Roman", "CMU Serif", "Cambria", "Georgia", "Times New Roman", serif;
                    max-width: 720px;
                    margin: 0 auto;
                    padding: 36px 40px;
                    color: #111111;
                    line-height: 1.64;
                    font-size: 11.5pt;
                    font-kerning: normal;
                    font-variant-ligatures: common-ligatures contextual;
                    font-feature-settings: "kern" 1, "liga" 1, "clig" 1;
                    text-rendering: optimizeLegibility;
                  }
                  .latex-doc-header { text-align: center; margin-bottom: 22px; padding-bottom: 14px; border-bottom: 1.5pt solid #111111; }
                  .latex-doc-header h1 { font-size: 16.5pt; font-weight: 700; line-height: 1.32; margin: 0 0 6px 0; color: #09090b; border: none; padding: 0; }
                  .latex-doc-meta { font-size: 9.5pt; font-style: italic; color: #52525b; }
                  h1 { font-size: 15pt; font-weight: 700; border-bottom: 1.2pt solid #18181b; padding-bottom: 4px; margin: 18px 0 10px; color: #09090b; }
                  h2 { font-size: 13pt; font-weight: 700; margin: 18px 0 8px; color: #09090b; border-bottom: 0.6pt solid #d4d4d8; padding-bottom: 3px; }
                  h3 { font-size: 11.8pt; font-weight: 700; margin: 14px 0 6px; color: #18181b; }
                  h4 { font-size: 11pt; font-weight: 700; font-style: italic; margin: 11px 0 5px; color: #27272a; }
                  p { margin: 0 0 9pt; text-align: justify; hyphens: auto; color: #111111; }
                  li { margin-bottom: 5pt; line-height: 1.6; color: #111111; }
                  strong { font-weight: 700; color: #09090b; }
                  table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 10pt; font-variant-numeric: lining-nums tabular-nums; border-top: 1.4pt solid #111111; border-bottom: 1.4pt solid #111111; page-break-inside: auto; }
                  tr { page-break-inside: avoid; }
                  th { padding: 6px 9px; text-align: left; font-weight: 700; color: #09090b; background: transparent; border-bottom: 0.8pt solid #3f3f46; }
                  td { padding: 6px 9px; text-align: left; vertical-align: top; border-bottom: 0.4pt solid #e4e4e7; }
                  tr:last-child td { border-bottom: none; }
                  blockquote { border-left: 2pt solid #27272a; margin: 12px 0; padding: 7px 14px; background: #fafaf9; font-style: italic; color: #27272a; }
                  code { font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace; background: #f4f4f5; padding: 1px 4px; font-size: 9pt; border-radius: 3px; }
                  pre { font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace; background: #fafaf9; border: 0.6pt solid #e4e4e7; border-left: 2pt solid #27272a; padding: 10px 12px; font-size: 9pt; line-height: 1.5; overflow-x: auto; page-break-inside: avoid; }
                  .math-block { margin: 11px 0; padding: 8px 12px; text-align: center; page-break-inside: avoid; }
                  .katex { font-size: 1.0em; }
                  .status-pill { display: inline-block; font-family: inherit; padding: 1px 7px; border-radius: 999px; font-size: 8.5pt; font-weight: 600; background: #f1f5f9; border: 0.6pt solid #cbd5e1; }
                  .status-pill-ok { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
                  .inline-citation-badge { display: inline-block; font-family: inherit; padding: 0.5px 6px; border-radius: 999px; font-size: 8.5pt; background: #f4f4f5; border: 0.6pt solid #d4d4d8; color: #3f3f46; }
                  .answer-figure { margin: 14px 0; text-align: center; page-break-inside: avoid; }
                  .answer-figure img { max-width: 100%; max-height: 420px; border: 0.6pt solid #d4d4d8; border-radius: 4px; }
                  .answer-figure figcaption { margin-top: 6px; font-size: 9.8pt; color: #27272a; }
                  .figure-locate-link, .figure-ext-link { display: none; }
                  @media print { body { max-width: none; padding: 0; } @page { size: A4; margin: 2.2cm; } }
                </style>
              </head>
              <body>
                <header class="latex-doc-header">
                  <h1>${safeTitle}</h1>
                  <div class="latex-doc-meta">ResearchDesk · Báo cáo Nghiên cứu · ${escapeHtml(printDate)}</div>
                </header>
                ${sanitizedHtml}
                <script>
                  window.onload = function() {
                    const triggerPrint = () => setTimeout(() => { window.print(); }, 250);
                    if (document.fonts && document.fonts.ready) {
                      document.fonts.ready.then(triggerPrint).catch(triggerPrint);
                    } else {
                      triggerPrint();
                    }
                  };
                <\/script>
              </body>
              </html>
            `);
            printWin.document.close();
          } else {
            showToast("Trình duyệt đang chặn cửa sổ pop-up in PDF.", "warn");
          }
        });
      }

      const checkSvgHtml = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>';

      // Copy primary answer button with checkmark swap + toast
      const copyBtn = card.querySelector(".btn-copy");
      if (copyBtn) {
        const origHtml = copyBtn.innerHTML;
        copyBtn.addEventListener("click", async () => {
          await copyTextToClipboard(displayAnswer);
          copyBtn.title = "Đã sao chép";
          copyBtn.classList.add("copied");
          copyBtn.innerHTML = `${checkSvgHtml}<span>Đã chép</span>`;
          showToast("Đã sao chép câu trả lời", "success", 1900);
          setTimeout(() => {
            copyBtn.title = "Sao chép câu trả lời";
            copyBtn.classList.remove("copied");
            copyBtn.innerHTML = origHtml;
          }, 1800);
        });
      }

      container.appendChild(card);
      attachMotionPlaybackButton(messageCard, data);
      const completedStage = ensureInlineLiveStage(messageCard);
      if (completedStage) {
        completedStage.loadCompletedRun(data, buildMotionSessionMeta(null, data));
      }
      updateLiveStageStrip(messageCard, data, true);
      if (options && options.animateReveal === true && window.ResearchDeskMotion && typeof window.ResearchDeskMotion.animateLiveAnswerReveal === "function") {
        window.ResearchDeskMotion.animateLiveAnswerReveal(card.querySelector(".chatbot-answer-body"), {
          charsPerSecond: 118,
        });
      }
      if (autoScroll) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    } catch (err) {
      console.error("[ResearchDesk] Critical error in renderFinalAnswer:", err);
      const fallbackCard = document.createElement("div");
      fallbackCard.className = "agent-output-block";
      const fallbackRaw = (data && (data.final_report || data.report || data.answer)) || "Đã thẩm định và hoàn tất nghiên cứu.";
      const fallbackText = singleDoc ? stripSingleDocFilenameCitations(fallbackRaw) : fallbackRaw;
      fallbackCard.innerHTML = `
        <div class="chatbot-answer-container" style="padding:14px; background:#ffffff; border-radius:8px; line-height:1.6;">
          <div class="chatbot-answer-body">
            ${renderMarkdown(fallbackText, citations, { singleDoc })}
          </div>
        </div>
      `;
      container.appendChild(fallbackCard);
      appendAnswerFigures(fallbackCard.querySelector(".chatbot-answer-body"), figures, { singleDoc });
      if (autoScroll) {
        fallbackCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  }

  // ==================== 7. UPDATE SIDECAR EVIDENCE ====================
  function renderSidecarQuoteHtml(rawQuote) {
    const quoteStr = String(rawQuote || "").trim();
    if (!quoteStr) return "";
    const hasMath = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|(?<!\\)\$[^$\n]+?\$|\\\([\s\S]+?\\\)/.test(quoteStr);
    if (!hasMath) {
      return `“${escapeHtml(quoteStr)}”`;
    }
    const mathTokens = [];
    const renderPiece = (expr, displayMode) => {
      const idx = mathTokens.length;
      const cleaned = normalizeUnicodeMathForKatex((expr || "").trim());
      let html = "";
      if (typeof window !== "undefined" && window.katex && typeof window.katex.renderToString === "function") {
        try {
          html = window.katex.renderToString(cleaned, { displayMode, throwOnError: false });
          html = displayMode
            ? `<div class="ev-math-block">${html}</div>`
            : `<span class="ev-math-inline">${html}</span>`;
        } catch (_err) {
          html = "";
        }
      }
      if (!html) {
        html = displayMode
          ? `<div class="ev-math-block">${escapeHtml(cleaned)}</div>`
          : `<code class="mono-code">${escapeHtml(cleaned)}</code>`;
      }
      const tok = `@@EVMATH${idx}@@`;
      mathTokens.push({ tok, html });
      return tok;
    };
    let staged = quoteStr.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (_m, d1, d2) => renderPiece(d1 || d2, true));
    staged = staged.replace(/(?<!\\)\$([^\$\n]+?)\$|\\\(([\s\S]+?)\\\)/g, (_m, i1, i2) => renderPiece(i1 || i2, false));
    // Also render bare LaTeX symbols in Vision equation legends (e.g. `\widehat{m}_t`, `\beta_1`, `\theta_t`, `\epsilon`)
    staged = staged.replace(
      /\\(?:widehat|widetilde|hat|tilde|bar|mathbf|mathcal|mathbb|sqrt|alpha|beta|gamma|delta|epsilon|varepsilon|theta|lambda|mu|sigma|tau|phi|psi|omega|nabla|partial)(?:\{[^{}]+\})*(?:[_^](?:\{[^{}]+\}|\\[a-zA-Z]+|[A-Za-z0-9]+))*/g,
      (bareSym) => renderPiece(bareSym, false)
    );
    // Also render bare single-letter math subscript/superscript symbols in legends (e.g. `g_t`, `m_t`, `v_t`, `x_i`)
    // while strictly skipping `@@EVMATH0@@` placeholders and multi-letter `snake_case` identifiers
    staged = staged.replace(
      /@@EVMATH\d+@@|(?<![A-Za-z0-9_\\])([A-Za-z](?:_(?:\{[^{}]+\}|[A-Za-z0-9]+)|\^(?:\{[^{}]+\}|[A-Za-z0-9]+))+)(?![A-Za-z0-9_])/g,
      (m, bareVar) => bareVar ? renderPiece(bareVar, false) : m
    );
    let safe = escapeHtml(staged);
    mathTokens.forEach(({ tok, html }) => {
      safe = safe.replace(tok, () => html);
    });
    return safe;
  }

  function cleanDisplayDocTitle(rawTitle) {
    return String(rawTitle || "")
      .replace(/^(?:gemini|doc)_corpus_[a-f0-9]+_/i, "")
      .replace(/^(?:gemini|doc)_[a-f0-9]+_/i, "")
      .replace(/\.(?:pdf|md|txt)$/i, "")
      .replace(/_/g, " ")
      .trim();
  }

  function syncSidecarHeaderFromEvidence(evidence) {
    const sidecarDocTitle = document.getElementById("sidecarDocTitle");
    if (!sidecarDocTitle) return;
    if (evidence && evidence.length > 0) {
      const seenLabels = [];
      const seenKeys = new Set();
      for (const ev of evidence) {
        const docId = ev.document_id || ev.doc_id || ev.filename || "";
        const docObj = docId ? resolveTargetDocument(docId) : null;
        const rawTitle = (docObj && (docObj.title || docObj.name)) || ev.doc_title || ev.title || docId || "";
        const label = cleanDisplayDocTitle(rawTitle);
        const key = label.toLowerCase();
        if (label && !seenKeys.has(key)) {
          seenKeys.add(key);
          seenLabels.push(label);
        }
      }
      if (seenLabels.length >= 2) {
        const summaryTitle = seenLabels.length === 2
          ? `${seenLabels[0]} + ${seenLabels[1]}`
          : `${seenLabels[0]} + ${seenLabels[1]} (+${seenLabels.length - 2})`;
        sidecarDocTitle.textContent = summaryTitle;
        sidecarDocTitle.title = `Đối soát ${seenLabels.length} tài liệu: ${seenLabels.join(", ")}`;
        return;
      }
      if (seenLabels.length === 1) {
        sidecarDocTitle.textContent = seenLabels[0];
        sidecarDocTitle.title = seenLabels[0];
        return;
      }
    }
    const selectedIds = Array.from(state.checkedDocIds || []);
    if (selectedIds.length === 1) {
      const docObj = resolveTargetDocument(selectedIds[0]);
      if (docObj) {
        const displayTitle = cleanDisplayDocTitle(docObj.title || docObj.name) || "Tài liệu học thuật";
        sidecarDocTitle.textContent = displayTitle;
        sidecarDocTitle.title = displayTitle;
        return;
      }
    } else if (selectedIds.length > 1) {
      const names = selectedIds
        .map(id => {
          const d = resolveTargetDocument(id);
          return d ? cleanDisplayDocTitle(d.title || d.name) : "";
        })
        .filter(Boolean);
      const multiLabel = names.length >= 2
        ? (names.length === 2 ? `${names[0]} + ${names[1]}` : `${names[0]} + ${names[1]} (+${names.length - 2})`)
        : `So sánh ${selectedIds.length} tài liệu`;
      sidecarDocTitle.textContent = multiLabel;
      sidecarDocTitle.title = names.length ? `Đang đối soát: ${names.join(", ")}` : `Đang đối soát ${selectedIds.length} tài liệu`;
    }
  }

  function matchFigureForEvidence(ev, figuresList) {
    if (ev?.figureBox || ev?.figure_box) return buildFigureBoxPayload(ev);
    const figs = Array.isArray(figuresList) ? figuresList : [];
    if (!figs.length || !ev) return null;
    const chunkId = String(ev.chunk_id || ev.source_unit_id || ev.unit_id || "");
    const figId = ev.figure_id || (chunkId.startsWith("fig-") ? chunkId.split(":")[0] : "");
    const docId = ev.catalog_id || ev.document_id || ev.doc_id;
    if (!figId || !docId) return null;
    const exact = figs.filter(f => f?.figure_id === figId && (f.catalog_id || f.document_id || f.doc_id) === docId &&
      Number(f.page) === Number(ev.page ?? ev.page_no) &&
      (!ev.document_sha256 || f.document_sha256 === ev.document_sha256));
    return exact.length === 1 ? buildFigureBoxPayload(exact[0]) : null;
  }

  function updateSidecarEvidence(evidence, figures = []) {
    const safeEvidence = Array.isArray(evidence) ? evidence : [];
    const safeFigures = Array.isArray(figures) ? figures : [];
    state.activeEvidence = safeEvidence;
    state.activeFigures = safeFigures;
    evidenceCountBadge.textContent = `${safeEvidence.length} trích dẫn`;
    syncSidecarHeaderFromEvidence(safeEvidence);

    if (!safeEvidence.length) {
      sidecarEvidenceList.innerHTML = `
        <div class="empty-sidecar">
          <p>Không có trích dẫn trực tiếp nào cho câu hỏi này.</p>
        </div>
      `;
      return;
    }

    const uniqueDocs = new Set(safeEvidence.map(ev => ev.document_id || ev.doc_id || ev.filename || "").filter(Boolean));
    const showDocLabel = uniqueDocs.size > 1;

    sidecarEvidenceList.innerHTML = safeEvidence.map((ev, idx) => {
      const rawPage = parseInt(ev.page ?? ev.page_no, 10);
      const pageNum = Number.isSafeInteger(rawPage) && rawPage > 0 ? rawPage : null;
      const quoteStr = ev.quote || ev.text || '';
      const docId = ev.document_id || ev.doc_id || ev.filename || "";
      const docObj = docId ? resolveTargetDocument(docId) : null;
      const shortDocName = ((docObj && (docObj.title || docObj.name)) || docId || "")
        .replace(/^(?:gemini|doc)_[a-f0-9]+_/i, "")
        .replace(/\.(?:pdf|md|txt)$/i, "")
        .replace(/_/g, " ")
        .trim();
      let matchScore = 100;
      if (typeof ev.score === 'number' && !isNaN(ev.score)) {
        matchScore = Math.max(10, Math.min(100, Math.round(ev.score > 1 ? ev.score : ev.score * 100)));
      } else if (typeof ev.confidence_score === 'number' && !isNaN(ev.confidence_score)) {
        matchScore = Math.max(10, Math.min(100, Math.round(ev.confidence_score > 1 ? ev.confidence_score : ev.confidence_score * 100)));
      }
      const hasDisplayMath = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]/.test(quoteStr);
      const matchedFig = matchFigureForEvidence(ev, safeFigures);
      return `
        <div class="evidence-card-mono" data-idx="${idx}" title="Nhấn để mở trang PDF gốc và đánh dấu vị trí trích dẫn">
          <div class="ev-header">
            <div class="ev-header-left">
              <span class="ev-badge-mono">${matchScore}% Khớp</span>
              ${matchedFig ? `<span class="ev-doc-chip" style="background:#fffbeb;border-color:#fde68a;color:#b45309;">Khung ${escapeHtml(matchedFig.label || "Hình")}</span>` : ""}
              ${showDocLabel && shortDocName ? `<span class="ev-doc-chip" title="${escapeHtml(shortDocName)}">${escapeHtml(shortDocName.slice(0, 26))}</span>` : ""}
            </div>
            <span class="ev-page">${pageNum ? `Trang ${pageNum}` : "Chưa xác định trang"}</span>
          </div>
          <div class="ev-quote${hasDisplayMath ? " ev-quote-math" : ""}">${renderSidecarQuoteHtml(quoteStr)}</div>
        </div>
      `;
    }).join("");

    sidecarEvidenceList.querySelectorAll(".evidence-card-mono").forEach(card => {
      card.addEventListener("click", () => {
        const idx = Number(card.dataset.idx);
        const ev = safeEvidence[idx];
        if (!ev) return;
        const pageNum = Number(ev.page ?? ev.page_no);
        const docId = ev.catalog_id || ev.document_id || ev.doc_id || ev.filename;
        if (!docId || !Number.isSafeInteger(pageNum) || pageNum < 1) return;
        const regions = pdfRegionsForEvidence(ev, pageNum);
        const figureBox = matchFigureForEvidence(ev, safeFigures);
        jumpToPdfPage(pageNum, docId, ev.quote || ev.text || "", {
          exactDocument: Boolean(ev.document_id),
          sha256: ev.document_sha256,
          regions,
          figureBox,
        });
      });
    });
  }

  function switchSidecarTab(targetTab) {
    document.querySelectorAll(".sidecar-tabs .tab-btn").forEach(t => {
      t.classList.toggle("active", t.dataset.tab === targetTab);
    });
    ["evidenceTab", "pdfViewerTab", "reportViewTab"].forEach(id => {
      const el = document.getElementById(id);
      if (el) {
        const isActive = (id === targetTab);
        el.classList.toggle("active", isActive);
        el.style.display = isActive ? "flex" : "none";
      }
    });
    if ((targetTab === "reportViewTab" || targetTab === "evidenceTab") && Array.isArray(state.activeEvidence) && state.activeEvidence.length > 0) {
      syncSidecarHeaderFromEvidence(state.activeEvidence);
    }
    if (targetTab === "pdfViewerTab") {
      if (pendingSidecarPdfTarget && pendingSidecarPdfTarget.docId) {
        const { docId, pageNo } = pendingSidecarPdfTarget;
        pendingSidecarPdfTarget = null;
        viewDocumentInSidecar(docId, { preserveTab: true, openIfCollapsed: false, pageNo });
      } else if (state.selectedDocId) {
        const expectedUrl = catalogPdfUrl(state.selectedDocId);
        if (currentPdfUrl !== expectedUrl) {
          viewDocumentInSidecar(state.selectedDocId, { preserveTab: true, openIfCollapsed: false, pageNo: 1 });
        }
      }
    }
  }

  // ==================== PDF.JS CONTINUOUS MULTI-PAGE VIEWER & EXACT CITATION HIGHLIGHT OVERLAY ====================
  let currentPdfDoc = null;
  let currentPdfUrl = null;
  let currentPdfDocId = null;
  let currentPdfDocName = null;
  let currentPdfSha256 = null;
  let renderedPdfUrl = null;

  function extractDocIdFromPdfUrl(docFileUrl) {
    const m = String(docFileUrl || "").match(/\/api\/documents\/([^/?#]+)\/file/i);
    if (!m) return null;
    try {
      return decodeURIComponent(m[1]);
    } catch (_) {
      return m[1];
    }
  }
  let renderedPdfScale = null;
  let currentPdfPage = 1;
  let highlightedPdfPage = null;
  let currentPdfScale = 1.0;
  let pdfAutoFitMode = true;
  let currentHighlightPhrase = null;
  let currentHighlightRegions = [];
  let currentFigureBox = null;
  let isPdfjsRendering = false;
  let pdfRenderJobCounter = 0;
  let activePdfCanvasTask = null;
  let activePdfLoadingTask = null;
  let activePdfLoadingUrl = null;
  let pendingSidecarPdfTarget = null;
  const pdfPageSlots = new Map();
  const activePageRenderTasks = new Map();
  const activeStagedRenderTasks = new Set();
  let pdfPageObserver = null;
  let pdfScrollListenerBound = false;
  let pdfScrollRafId = null;

  // Client-side LRU cache of parsed PDFDocumentProxy instances so switching back to any recent chat's PDF is ~20ms
  const pdfDocCache = new Map();
  const pdfPreloadTasks = new Map();
  const PDF_DOC_CACHE_MAX = 8;

  function disposeStagedPdfPage(stagedCanvas, stagedTextLayer) {
    if (stagedCanvas) {
      try {
        stagedCanvas.width = 0;
        stagedCanvas.height = 0;
      } catch (_) {}
    }
    if (stagedTextLayer) {
      try {
        stagedTextLayer.innerHTML = "";
      } catch (_) {}
    }
  }

  function cancelAllPdfPageRenders() {
    if (pdfPageObserver) {
      try { pdfPageObserver.disconnect(); } catch (_) {}
      pdfPageObserver = null;
    }
    if (activePdfCanvasTask && typeof activePdfCanvasTask.cancel === "function") {
      try { activePdfCanvasTask.cancel(); } catch (_) {}
      activePdfCanvasTask = null;
    }
    for (const task of activePageRenderTasks.values()) {
      if (task && typeof task.cancel === "function") {
        try { task.cancel(); } catch (_) {}
      }
    }
    activePageRenderTasks.clear();
    for (const task of Array.from(activeStagedRenderTasks)) {
      if (task && typeof task.cancel === "function") {
        try { task.cancel(); } catch (_) {}
      }
    }
    activeStagedRenderTasks.clear();
  }

  function cachePdfDocument(docFileUrl, pdfDoc) {
    if (!docFileUrl || !pdfDoc) return;
    if (pdfDocCache.has(docFileUrl)) pdfDocCache.delete(docFileUrl);
    pdfDocCache.set(docFileUrl, pdfDoc);
    while (pdfDocCache.size > PDF_DOC_CACHE_MAX) {
      let evicted = false;
      for (const [key, docObj] of pdfDocCache.entries()) {
        if (key !== currentPdfUrl && key !== docFileUrl) {
          pdfDocCache.delete(key);
          try { if (docObj && typeof docObj.destroy === "function") docObj.destroy(); } catch (_) {}
          evicted = true;
          break;
        }
      }
      if (!evicted) break;
    }
  }

  function invalidatePdfCacheForDoc(docId) {
    if (!docId) return;
    for (const cache of [pdfDocCache, pdfPreloadTasks]) {
      for (const [url, entry] of cache) {
        if (extractDocIdFromPdfUrl(url) !== docId) continue;
        cache.delete(url);
        try { entry?.destroy?.(); } catch (_) {}
      }
    }
    if (pendingSidecarPdfTarget && pendingSidecarPdfTarget.docId === docId) {
      pendingSidecarPdfTarget = null;
    }
    if (extractDocIdFromPdfUrl(currentPdfUrl) === docId || extractDocIdFromPdfUrl(renderedPdfUrl) === docId) {
      clearStalePdfCanvas();
    }
  }

  function clearStalePdfCanvas(loadingLabel = "") {
    pdfRenderJobCounter++;
    cancelAllPdfPageRenders();
    if (activePdfLoadingTask && typeof activePdfLoadingTask.destroy === "function") {
      try { activePdfLoadingTask.destroy(); } catch (_) {}
      activePdfLoadingTask = null;
      activePdfLoadingUrl = null;
    }
    const pagesStack = document.getElementById("pdfPagesStack");
    const page1Wrapper = document.getElementById("pdfPageWrapper");
    if (pagesStack && page1Wrapper) {
      Array.from(pagesStack.children).forEach(child => {
        if (child !== page1Wrapper) child.remove();
      });
    }
    const canvas = document.getElementById("pdfCanvas");
    const textLayerDiv = document.getElementById("pdfTextLayer");
    const highlightLayer = document.getElementById("pdfHighlightLayer");
    const indicator = document.getElementById("pdfPageIndicator");
    if (canvas) {
      const ctx = canvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
    if (textLayerDiv) textLayerDiv.innerHTML = "";
    if (highlightLayer) highlightLayer.innerHTML = "";
    if (indicator && loadingLabel) {
      indicator.textContent = "Đang tải...";
    }
    pdfPageSlots.clear();
    currentPdfUrl = null;
    currentPdfDocId = null;
    currentPdfDocName = null;
    currentPdfDoc = null;
    renderedPdfUrl = null;
    renderedPdfScale = null;
    highlightedPdfPage = null;
  }

  function updateVisiblePdfPageIndicator() {
    if (!currentPdfDoc || pdfPageSlots.size === 0) return;
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    if (!pdfjsContainer || pdfjsContainer.style.display === "none") return;
    const viewMid = pdfjsContainer.scrollTop + pdfjsContainer.clientHeight * 0.35;
    let bestPage = currentPdfPage || 1;
    let bestDist = Infinity;
    for (const [pNo, slot] of pdfPageSlots.entries()) {
      const top = slot.wrapper.offsetTop;
      const bottom = top + slot.wrapper.offsetHeight;
      if (viewMid >= top && viewMid <= bottom) {
        bestPage = pNo;
        break;
      }
      const dist = Math.min(Math.abs(viewMid - top), Math.abs(viewMid - bottom));
      if (dist < bestDist) {
        bestDist = dist;
        bestPage = pNo;
      }
    }
    if (bestPage !== currentPdfPage) {
      currentPdfPage = bestPage;
      const pageInd = document.getElementById("pdfPageIndicator");
      if (pageInd) pageInd.textContent = `Trang ${currentPdfPage} / ${currentPdfDoc.numPages}`;
    }
  }

  function bindPdfContainerScrollTracker() {
    if (pdfScrollListenerBound) return;
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    if (!pdfjsContainer) return;
    pdfScrollListenerBound = true;
    pdfjsContainer.addEventListener("scroll", () => {
      if (pdfScrollRafId !== null) return;
      pdfScrollRafId = requestAnimationFrame(() => {
        pdfScrollRafId = null;
        updateVisiblePdfPageIndicator();
      });
    }, { passive: true });
  }

  function clearActivePdfHighlights() {
    if (highlightedPdfPage !== null && pdfPageSlots.has(highlightedPdfPage)) {
      const prevSlot = pdfPageSlots.get(highlightedPdfPage);
      if (prevSlot && prevSlot.highlightLayer) prevSlot.highlightLayer.innerHTML = "";
      if (prevSlot && prevSlot.textLayer) {
        prevSlot.textLayer.querySelectorAll(".pdf-highlight-match").forEach(el => el.classList.remove("pdf-highlight-match"));
      }
    }
    highlightedPdfPage = null;
  }

  function applyCitationOverlayOnSlot(slot, pageNo, highlightText, regions, figureBox) {
    if (!slot?.highlightLayer || !slot.viewport) return { matchedCount: 0, scrollTarget: null };
    slot.highlightLayer.innerHTML = "";
    slot.textLayer?.querySelectorAll(".pdf-highlight-match").forEach(el => el.classList.remove("pdf-highlight-match"));
    const match = computeExactHighlightRectsForTheatre({
      slot, pageNo, quote: highlightText, regions, figureBox, scale: currentPdfScale,
      document_sha256: getMountedPdfSha256(),
    });
    const scrollTarget = renderPdfRegionOverlays(slot.highlightLayer, match, figureBox?.label);
    return { matchedCount: match.ribbons.length, status: match.status, scrollTarget };
  }

  function isCancelSignalAborted(cancelSignal) {
    if (!cancelSignal) return false;
    if (typeof cancelSignal === "function") return Boolean(cancelSignal());
    if (typeof cancelSignal.isCancelled === "function") return Boolean(cancelSignal.isCancelled());
    return Boolean(cancelSignal.aborted || cancelSignal.cancelled);
  }

  async function renderPdfPageToTargets(
    page,
    {
      scale,
      canvas,
      textLayer,
      wrapper = null,
      highlightLayer = null,
      cancelSignal = null,
      expectedJobId = null,
      trackPageNo = null,
      offscreen = false,
    } = {}
  ) {
    const isStaleOrCancelled = () =>
      isCancelSignalAborted(cancelSignal) ||
      (expectedJobId !== null && expectedJobId !== pdfRenderJobCounter);

    if (!page || !canvas || !textLayer) {
      return { status: "error", error: new Error("Missing PDF render target") };
    }
    if (isStaleOrCancelled()) return { status: "cancelled" };

    let renderTask = null;
    let textLayerTask = null;
    const cancelActiveTasks = () => {
      try { if (renderTask && typeof renderTask.cancel === "function") renderTask.cancel(); } catch (_) {}
      try { if (textLayerTask && typeof textLayerTask.cancel === "function") textLayerTask.cancel(); } catch (_) {}
    };

    let unsubCancel = null;
    if (cancelSignal && typeof cancelSignal.onCancel === "function") {
      unsubCancel = cancelSignal.onCancel(cancelActiveTasks);
    }

    try {
      const viewport = page.getViewport({ scale });
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const ctx = canvas.getContext("2d");
      canvas.width = Math.floor(viewport.width * dpr);
      canvas.height = Math.floor(viewport.height * dpr);
      canvas.style.width = `${viewport.width}px`;
      canvas.style.height = `${viewport.height}px`;
      if (ctx) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      if (wrapper) {
        wrapper.style.width = `${viewport.width}px`;
        wrapper.style.height = `${viewport.height}px`;
        wrapper.style.setProperty("--scale-factor", String(scale));
      }
      if (highlightLayer) {
        highlightLayer.style.width = `${viewport.width}px`;
        highlightLayer.style.height = `${viewport.height}px`;
      }
      textLayer.style.width = `${viewport.width}px`;
      textLayer.style.height = `${viewport.height}px`;
      textLayer.style.setProperty("--scale-factor", String(scale));

      if (isStaleOrCancelled()) return { status: "cancelled" };

      renderTask = page.render({ canvasContext: ctx, viewport });
      if (offscreen) {
        if (renderTask) activeStagedRenderTasks.add(renderTask);
      } else if (trackPageNo !== null) {
        activePageRenderTasks.set(trackPageNo, renderTask);
        activePdfCanvasTask = renderTask;
      }
      if (isStaleOrCancelled()) {
        cancelActiveTasks();
        return { status: "cancelled" };
      }

      await renderTask.promise;
      if (offscreen) {
        if (renderTask) activeStagedRenderTasks.delete(renderTask);
      } else if (trackPageNo !== null) {
        if (activePageRenderTasks.get(trackPageNo) === renderTask) {
          activePageRenderTasks.delete(trackPageNo);
        }
        if (activePdfCanvasTask === renderTask) activePdfCanvasTask = null;
      }
      renderTask = null;
      if (isStaleOrCancelled()) return { status: "cancelled" };

      const textContent = await page.getTextContent();
      if (isStaleOrCancelled()) return { status: "cancelled" };

      const textDivs = [];
      textLayer.innerHTML = "";
      if (window.pdfjsLib && window.pdfjsLib.renderTextLayer) {
        textLayerTask = window.pdfjsLib.renderTextLayer({
          textContentSource: textContent,
          container: textLayer,
          viewport: viewport,
          textDivs: textDivs,
        });
        if (offscreen && textLayerTask) {
          activeStagedRenderTasks.add(textLayerTask);
        }
        if (isStaleOrCancelled()) {
          cancelActiveTasks();
          return { status: "cancelled" };
        }
        if (textLayerTask && textLayerTask.promise) {
          await textLayerTask.promise;
        }
        if (offscreen && textLayerTask) {
          activeStagedRenderTasks.delete(textLayerTask);
        }
        textLayerTask = null;
      }
      if (isStaleOrCancelled()) return { status: "cancelled" };

      return { status: "ok", viewport, textContent, textDivs };
    } catch (err) {
      if (isStaleOrCancelled()) return { status: "cancelled" };
      if (err && err.name === "RenderingCancelledException") return { status: "cancelled" };
      return { status: "error", error: err };
    } finally {
      if (offscreen) {
        if (renderTask) activeStagedRenderTasks.delete(renderTask);
        if (textLayerTask) activeStagedRenderTasks.delete(textLayerTask);
      } else if (trackPageNo !== null) {
        if (renderTask && activePageRenderTasks.get(trackPageNo) === renderTask) {
          activePageRenderTasks.delete(trackPageNo);
        }
        if (renderTask && activePdfCanvasTask === renderTask) {
          activePdfCanvasTask = null;
        }
      }
      if (typeof unsubCancel === "function") unsubCancel();
    }
  }

  async function ensurePdfPageRendered(pageNo, expectedJobId, cancelSignal = null) {
    if (isCancelSignalAborted(cancelSignal)) return null;
    const slot = pdfPageSlots.get(pageNo);
    if (!slot || !currentPdfDoc) return null;
    if (slot.rendered) return slot;
    if (slot.renderPromise) {
      const existing = await slot.renderPromise;
      if (isCancelSignalAborted(cancelSignal) || expectedJobId !== pdfRenderJobCounter) return null;
      return existing;
    }

    const runRender = async () => {
      try {
        const page = await currentPdfDoc.getPage(pageNo);
        if (isCancelSignalAborted(cancelSignal) || expectedJobId !== pdfRenderJobCounter || !pdfPageSlots.has(pageNo)) return null;

        const renderRes = await renderPdfPageToTargets(page, {
          scale: currentPdfScale,
          canvas: slot.canvas,
          textLayer: slot.textLayer,
          wrapper: slot.wrapper,
          highlightLayer: slot.highlightLayer,
          cancelSignal,
          expectedJobId,
          trackPageNo: pageNo,
          offscreen: false,
        });
        if (!renderRes || renderRes.status !== "ok") {
          if (renderRes && renderRes.status === "error") {
            console.warn(`[PDF.js] Page ${pageNo} render warning:`, renderRes.error);
          }
          return null;
        }
        if (isCancelSignalAborted(cancelSignal) || expectedJobId !== pdfRenderJobCounter || !pdfPageSlots.has(pageNo)) return null;

        if (slot.placeholderEl) {
          slot.placeholderEl.style.display = "none";
        }
        slot.viewport = renderRes.viewport;
        slot.textContent = renderRes.textContent;
        slot.textDivs = renderRes.textDivs;
        slot.rendered = true;

        // Re-apply active citation highlight automatically if this page is the highlighted target (e.g. after zoom)
        if (highlightedPdfPage === pageNo && (currentHighlightPhrase || currentFigureBox || (currentHighlightRegions && currentHighlightRegions.length))) {
          applyCitationOverlayOnSlot(slot, pageNo, currentHighlightPhrase, currentHighlightRegions, currentFigureBox);
        }
        return slot;
      } catch (err) {
        if (isCancelSignalAborted(cancelSignal)) return null;
        if (err && err.name === "RenderingCancelledException") return null;
        console.warn(`[PDF.js] Page ${pageNo} render warning:`, err);
        return null;
      } finally {
        slot.renderPromise = null;
      }
    };

    slot.renderPromise = runRender();
    return slot.renderPromise;
  }

  function mountPdfPagesStack(pdfDoc, docFileUrl, baseViewport, scale, myJobId, docId = null, { preparedPage = null } = {}) {
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pagesStack = document.getElementById("pdfPagesStack");
    const page1Wrapper = document.getElementById("pdfPageWrapper");
    const page1Canvas = document.getElementById("pdfCanvas");
    const page1Highlight = document.getElementById("pdfHighlightLayer");
    const page1Text = document.getElementById("pdfTextLayer");
    if (!pdfjsContainer || !pagesStack || !page1Wrapper || !page1Canvas || !page1Highlight || !page1Text) return false;

    const resolvedDocId = docId || extractDocIdFromPdfUrl(docFileUrl) || "";
    pagesStack.dataset.docId = resolvedDocId;

    cancelAllPdfPageRenders();
    pdfPageSlots.clear();

    // Remove previous pages 2..N while keeping Page 1's canonical DOM IDs intact
    Array.from(pagesStack.children).forEach(child => {
      if (child !== page1Wrapper) child.remove();
    });
    page1Wrapper.querySelectorAll(".pdf-live-theatre-layer, .pdf-live-scanbeam").forEach(el => el.remove());

    const initW = `${baseViewport.width}px`;
    const initH = `${baseViewport.height}px`;
    const scaleStr = String(scale);
    const hasPreparedPage1 = Boolean(preparedPage && preparedPage.pageNo === 1 && preparedPage.viewport);
    const p1W = hasPreparedPage1 ? `${preparedPage.viewport.width}px` : initW;
    const p1H = hasPreparedPage1 ? `${preparedPage.viewport.height}px` : initH;

    // Reset Page 1 slot (or populate synchronously from prepared off-DOM page 1)
    page1Wrapper.className = "pdf-page-wrapper";
    page1Wrapper.dataset.page = "1";
    page1Wrapper.dataset.docId = resolvedDocId;
    page1Wrapper.style.width = p1W;
    page1Wrapper.style.height = p1H;
    page1Wrapper.style.setProperty("--scale-factor", scaleStr);
    page1Highlight.innerHTML = "";
    page1Highlight.style.width = p1W;
    page1Highlight.style.height = p1H;
    page1Text.innerHTML = "";
    page1Text.style.width = p1W;
    page1Text.style.height = p1H;
    page1Text.style.setProperty("--scale-factor", scaleStr);

    if (hasPreparedPage1) {
      page1Canvas.width = preparedPage.canvas.width;
      page1Canvas.height = preparedPage.canvas.height;
      page1Canvas.style.width = preparedPage.canvas.style.width || p1W;
      page1Canvas.style.height = preparedPage.canvas.style.height || p1H;
      const p1Ctx = page1Canvas.getContext("2d");
      if (p1Ctx) {
        p1Ctx.setTransform(1, 0, 0, 1, 0, 0);
        p1Ctx.clearRect(0, 0, page1Canvas.width, page1Canvas.height);
        if (preparedPage.canvas.width > 0 && preparedPage.canvas.height > 0 && typeof p1Ctx.drawImage === "function") {
          p1Ctx.drawImage(preparedPage.canvas, 0, 0);
        }
      }
      if (preparedPage.textLayer) {
        if (typeof preparedPage.textLayer.firstChild !== "undefined") {
          while (preparedPage.textLayer.firstChild) {
            page1Text.appendChild(preparedPage.textLayer.firstChild);
          }
        } else if (Array.isArray(preparedPage.textLayer.children) && preparedPage.textLayer.children.length > 0) {
          for (const child of Array.from(preparedPage.textLayer.children)) {
            page1Text.appendChild(child);
          }
        } else if (preparedPage.textLayer.innerHTML) {
          page1Text.innerHTML = preparedPage.textLayer.innerHTML;
        }
      }
      disposeStagedPdfPage(preparedPage.canvas, null);
    } else {
      const p1Ctx = page1Canvas.getContext("2d");
      if (p1Ctx) p1Ctx.clearRect(0, 0, page1Canvas.width, page1Canvas.height);
      page1Canvas.style.width = p1W;
      page1Canvas.style.height = p1H;
    }

    let p1Placeholder = page1Wrapper.querySelector(".pdf-page-placeholder-label");
    if (!p1Placeholder) {
      p1Placeholder = document.createElement("div");
      p1Placeholder.className = "pdf-page-placeholder-label";
      page1Wrapper.appendChild(p1Placeholder);
    }
    p1Placeholder.textContent = "Trang 1";
    p1Placeholder.style.display = hasPreparedPage1 ? "none" : "flex";

    pdfPageSlots.set(1, {
      pageNo: 1,
      page: 1,
      docId: resolvedDocId || null,
      wrapper: page1Wrapper,
      canvas: page1Canvas,
      highlightLayer: page1Highlight,
      textLayer: page1Text,
      placeholderEl: p1Placeholder,
      rendered: hasPreparedPage1,
      renderPromise: null,
      viewport: hasPreparedPage1 ? preparedPage.viewport : null,
      textContent: hasPreparedPage1 ? preparedPage.textContent : null,
      textDivs: hasPreparedPage1 ? preparedPage.textDivs : null,
    });

    // Mount lightweight placeholders for Pages 2..numPages in one off-DOM fragment
    // (attaching any pre-rendered off-DOM target page synchronously while keeping other pages lazy)
    const frag = document.createDocumentFragment();
    for (let p = 2; p <= pdfDoc.numPages; p++) {
      const isPrepared = Boolean(preparedPage && preparedPage.pageNo === p && preparedPage.viewport);
      const pageW = isPrepared ? `${preparedPage.viewport.width}px` : initW;
      const pageH = isPrepared ? `${preparedPage.viewport.height}px` : initH;

      const wrapper = document.createElement("div");
      wrapper.className = "pdf-page-wrapper";
      wrapper.dataset.page = String(p);
      wrapper.dataset.docId = resolvedDocId;
      wrapper.style.width = pageW;
      wrapper.style.height = pageH;
      wrapper.style.setProperty("--scale-factor", scaleStr);

      const canvas = isPrepared ? preparedPage.canvas : document.createElement("canvas");
      canvas.className = "pdf-page-canvas";
      if (!isPrepared) {
        canvas.style.width = pageW;
        canvas.style.height = pageH;
      }

      const highlightLayer = document.createElement("div");
      highlightLayer.className = "pdf-highlight-layer";
      highlightLayer.style.width = pageW;
      highlightLayer.style.height = pageH;

      const textLayer = isPrepared ? preparedPage.textLayer : document.createElement("div");
      textLayer.className = "textLayer pdf-text-layer";
      textLayer.style.width = pageW;
      textLayer.style.height = pageH;
      textLayer.style.setProperty("--scale-factor", scaleStr);

      const placeholderEl = document.createElement("div");
      placeholderEl.className = "pdf-page-placeholder-label";
      placeholderEl.textContent = `Trang ${p}`;
      if (isPrepared) {
        placeholderEl.style.display = "none";
      }

      wrapper.append(canvas, highlightLayer, textLayer, placeholderEl);
      frag.appendChild(wrapper);

      pdfPageSlots.set(p, {
        pageNo: p,
        page: p,
        docId: resolvedDocId || null,
        wrapper,
        canvas,
        highlightLayer,
        textLayer,
        placeholderEl,
        rendered: isPrepared,
        renderPromise: null,
        viewport: isPrepared ? preparedPage.viewport : null,
        textContent: isPrepared ? preparedPage.textContent : null,
        textDivs: isPrepared ? preparedPage.textDivs : null,
      });
    }
    pagesStack.appendChild(frag);

    renderedPdfUrl = docFileUrl;
    renderedPdfScale = scale;
    bindPdfContainerScrollTracker();

    // Lazy-render pages smoothly as user scrolls through the entire PDF document
    if (typeof IntersectionObserver !== "undefined") {
      pdfPageObserver = new IntersectionObserver(
        (entries) => {
          if (myJobId !== pdfRenderJobCounter) return;
          for (const entry of entries) {
            if (!entry.isIntersecting) continue;
            const pNo = parseInt(entry.target.dataset.page || "", 10);
            if (Number.isSafeInteger(pNo) && pNo >= 1) {
              ensurePdfPageRendered(pNo, myJobId);
            }
          }
        },
        { root: pdfjsContainer, rootMargin: "220px 0px", threshold: 0.01 }
      );
      for (const slot of pdfPageSlots.values()) {
        if (!slot.rendered) {
          pdfPageObserver.observe(slot.wrapper);
        }
      }
    }
    return true;
  }

  function scrollToPdfPage(pageNo, { smooth = true } = {}) {
    if (!currentPdfDoc) return;
    const targetPage = Math.min(Math.max(1, parseInt(pageNo, 10) || 1), currentPdfDoc.numPages);
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const slot = pdfPageSlots.get(targetPage);
    if (!pdfjsContainer || !slot) return;

    currentPdfPage = targetPage;
    const pageInd = document.getElementById("pdfPageIndicator");
    if (pageInd) pageInd.textContent = `Trang ${currentPdfPage} / ${currentPdfDoc.numPages}`;

    const targetTop = Math.max(0, slot.wrapper.offsetTop - 12);
    if (smooth && typeof pdfjsContainer.scrollTo === "function") {
      pdfjsContainer.scrollTo({ top: targetTop, behavior: "smooth" });
    } else {
      pdfjsContainer.scrollTop = targetTop;
    }
    ensurePdfPageRendered(targetPage, pdfRenderJobCounter);
    if (targetPage + 1 <= currentPdfDoc.numPages) {
      ensurePdfPageRendered(targetPage + 1, pdfRenderJobCounter);
    }
  }

  function preloadPdfDocument(docFileUrl) {
    if (!docFileUrl || typeof window.pdfjsLib === "undefined") return;
    if (pdfDocCache.has(docFileUrl) || pdfPreloadTasks.has(docFileUrl) || activePdfLoadingUrl === docFileUrl) return;
    try {
      window.pdfjsLib.GlobalWorkerOptions.workerSrc = "assets/vendor/pdf.worker.min.js";
      const task = window.pdfjsLib.getDocument(docFileUrl);
      pdfPreloadTasks.set(docFileUrl, task);
      task.promise.then((doc) => {
        pdfPreloadTasks.delete(docFileUrl);
        cachePdfDocument(docFileUrl, doc);
      }).catch(() => {
        pdfPreloadTasks.delete(docFileUrl);
      });
    } catch (_) {}
  }

  async function getOrLoadPdfDocument(docFileUrl) {
    if (pdfDocCache.has(docFileUrl)) {
      const cached = pdfDocCache.get(docFileUrl);
      pdfDocCache.delete(docFileUrl);
      pdfDocCache.set(docFileUrl, cached);
      return cached;
    }
    if (pdfPreloadTasks.has(docFileUrl)) {
      const existingPreload = pdfPreloadTasks.get(docFileUrl);
      const loadedDoc = await existingPreload.promise;
      pdfPreloadTasks.delete(docFileUrl);
      cachePdfDocument(docFileUrl, loadedDoc);
      return loadedDoc;
    }
    if (activePdfLoadingTask && activePdfLoadingUrl !== docFileUrl) {
      try { if (typeof activePdfLoadingTask.destroy === "function") activePdfLoadingTask.destroy(); } catch (_) {}
      activePdfLoadingTask = null;
      activePdfLoadingUrl = null;
    }
    const loadingTask = window.pdfjsLib.getDocument(docFileUrl);
    activePdfLoadingTask = loadingTask;
    activePdfLoadingUrl = docFileUrl;
    try {
      const loadedDoc = await loadingTask.promise;
      cachePdfDocument(docFileUrl, loadedDoc);
      return loadedDoc;
    } finally {
      if (activePdfLoadingTask === loadingTask) {
        activePdfLoadingTask = null;
        activePdfLoadingUrl = null;
      }
    }
  }

  function computePdfFitWidthScale(page, containerEl) {
    const baseViewport = page.getViewport({ scale: 1.0 });
    const rawW = (containerEl && containerEl.clientWidth)
      || (sidecar && sidecar.clientWidth)
      || 480;
    const availW = Math.max(260, rawW - 28);
    const ratio = availW / Math.max(1, baseViewport.width);
    return Math.min(1.85, Math.max(0.55, Math.round(ratio * 100) / 100));
  }

  function syncPdfFitWidthButton() {
    const fitBtn = document.getElementById("pdfFitWidthBtn");
    if (fitBtn) fitBtn.classList.toggle("active", pdfAutoFitMode);
  }

  function normalizeDocLookupKey(str) {
    if (!str) return "";
    return String(str)
      .replace(/^(?:gemini|doc)_corpus_[a-f0-9]+_/i, "")
      .replace(/^(?:gemini|doc)_[a-f0-9]+_/i, "")
      .replace(/^(?:gemini|doc)_/i, "")
      .replace(/\.(?:pdf|md|txt)$/i, "")
      .replace(/[_\s-]+/g, " ")
      .trim()
      .toLowerCase();
  }

  function resolveTargetDocument(docId) {
    const docs = state.documents || [];
    if (docId) {
      const rawId = String(docId).trim();
      const normKey = normalizeDocLookupKey(rawId);
      // 1. Exact ID or name match
      let found = docs.find(d => d.id === rawId || d.doc_id === rawId || d.name === rawId);
      if (found) return found;
      // 2. Normalized title/filename match
      if (normKey) {
        found = docs.find(d => {
          const dNormId = normalizeDocLookupKey(d.id || "");
          const dNormName = normalizeDocLookupKey(d.name || d.title || "");
          return dNormId === normKey || dNormName === normKey ||
                 (dNormId && (dNormId.includes(normKey) || normKey.includes(dNormId))) ||
                 (dNormName && (dNormName.includes(normKey) || normKey.includes(dNormName)));
        });
        if (found) return found;
      }
    }
    if (state.selectedDocId) {
      const sel = docs.find(d => d.id === state.selectedDocId);
      if (sel) return sel;
    }
    return docs[0] || null;
  }

  function computeOverlayRectFromDescriptor(desc, viewport, scale) {
    if (!desc || !viewport) return null;
    const region = desc.pdfjs_region || desc;
    const w = Number(viewport.width);
    const h = Number(viewport.height);
    if (!(w > 0 && h > 0)) return null;
    const validBox = box => Array.isArray(box) && box.length === 4 && box.every(Number.isFinite) &&
      box[2] > box[0] && box[3] > box[1];
    const rect = ([x0, y0, x1, y1]) => {
      if (![x0, y0, x1, y1].every(Number.isFinite) || x0 < -0.5 || y0 < -0.5 || x1 > w + 0.5 || y1 > h + 0.5) return null;
      const width = x1 - x0;
      const height = y1 - y0;
      if (width <= 2 || height <= 2 || (width >= w * 0.94 && height >= h * 0.88)) return null;
      return { left: x0, top: y0, width, height };
    };

    // Native user-space PDF boxes use the complete viewport transform, including CropBox.
    if (region.pdf_bbox != null) {
      if (!validBox(region.pdf_bbox) || typeof viewport.convertToViewportRectangle !== "function") return null;
      const [ax, ay, bx, by] = viewport.convertToViewportRectangle(region.pdf_bbox);
      return rect([Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)]);
    }

    // Backend normalized/visual boxes are relative to the already cropped, rotated page.
    // Raw PyMuPDF point boxes are relative to the unrotated page. Rotate exactly once.
    const { normalized_bbox: norm, visual_bbox: visual, bbox } = region;
    const box = norm ?? visual ?? bbox;
    if (!validBox(box)) return null;
    const nativeAngle = Number(region.page_rotation ?? 0);
    const viewAngle = Number(viewport.rotation ?? nativeAngle);
    const isFraction = norm != null || (!visual && box[2] <= 1 && box[3] <= 1);
    const sourceAngle = (isFraction || visual) ? Number(region.page_rotation ?? viewAngle) : 0;
    const angle = ((viewAngle - sourceAngle) % 360 + 360) % 360;
    if (![0, 90, 180, 270].includes(angle)) return null;
    const factor = Number(viewport.scale || scale || 1);
    const [sourceW, sourceH] = angle % 180 ? [h, w] : [w, h];
    const sx = isFraction ? sourceW : factor;
    const sy = isFraction ? sourceH : factor;
    const [x0, y0, x1, y1] = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy];
    if (angle === 90) return rect([w - y1, x0, w - y0, x1]);
    if (angle === 180) return rect([w - x1, h - y1, w - x0, h - y0]);
    if (angle === 270) return rect([y0, h - x1, y1, h - x0]);
    return rect([x0, y0, x1, y1]);
  }

  function renderPdfRegionOverlays(highlightLayer, match, label) {
    const isFrame = Boolean(match.figureRect);
    const className = isFrame ? "pdf-figure-frame" :
      (match.status === "VERIFIED_REGION" ? "pdf-region-yellow-box" : "pdf-text-highlight-ribbon");
    let first = null;
    for (const rect of isFrame ? [match.figureRect] : match.ribbons) {
      const box = document.createElement("div");
      box.className = className;
      for (const key of ["left", "top", "width", "height"]) box.style[key] = rect[key] + "px";
      if (isFrame) {
        const badge = document.createElement("span");
        badge.className = "pdf-figure-frame-badge";
        badge.textContent = "Khung ảnh trích xuất · " + (label || "Figure");
        box.appendChild(badge);
      }
      highlightLayer.appendChild(box);
      if (!first) first = box;
    }
    return first;
  }

  async function renderPdfWithHighlight(docFileUrl, pageNo, highlightText = null, { regions = [], figureBox = null, forceRebuild = false, isLiveSync = false, cancelSignal = null, onSwapCommit = null } = {}) {
    const isAborted = () => isCancelSignalAborted(cancelSignal);
    if (isAborted()) return "cancelled";

    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pdfjsToolbar = document.getElementById("pdfjsToolbar");
    const pdfWrapper = document.getElementById("pdfFrameWrapper");
    const mdViewer = document.getElementById("docMdViewer");
    const canvas = document.getElementById("pdfCanvas");
    const textLayerDiv = document.getElementById("pdfTextLayer");

    if (typeof window.pdfjsLib === "undefined" || !canvas || !textLayerDiv) {
      if (isAborted()) return "cancelled";
      console.warn("PDF.js library not ready, falling back to native iframe");
      if (pdfjsContainer) pdfjsContainer.style.display = "none";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "block";
      return false;
    }

    const isDocChange = (currentPdfUrl !== docFileUrl || !currentPdfDoc);
    const deferLiveSwap = Boolean(isLiveSync && isDocChange);
    const startJobId = pdfRenderJobCounter;
    let myJobId = pdfRenderJobCounter;
    if (!deferLiveSwap && (isDocChange || forceRebuild)) {
      myJobId = ++pdfRenderJobCounter;
      cancelAllPdfPageRenders();
    }

    let stagedCanvasRef = null;
    let stagedTextLayerRef = null;

    try {
      if (!deferLiveSwap) {
        isPdfjsRendering = true;
      }
      window.pdfjsLib.GlobalWorkerOptions.workerSrc = "assets/vendor/pdf.worker.min.js";

      if (!deferLiveSwap) {
        // Immediately hide native iframe & markdown viewer so two viewers never stack
        if (pdfWrapper) {
          pdfWrapper.style.display = "none";
          if (pdfFrame && pdfFrame.src !== "about:blank") {
            pdfFrame.src = "about:blank";
          }
        }
        if (mdViewer) mdViewer.style.display = "none";
      }

      let pdfDocToUse = currentPdfDoc;
      let page1 = null;
      let targetPage = Math.max(1, parseInt(pageNo, 10) || 1);
      let hasCitationOverlay = Boolean(highlightText || figureBox || (Array.isArray(regions) && regions.length > 0));
      let needMountStack = false;
      let renderedSlot = null;

      if (deferLiveSwap) {
        // P1: Prepare the target page completely off-DOM (getDocument -> getPage -> render canvas + textLayer)
        // while keeping the currently viewed PDF, title, page indicator, scroll position, and highlights intact.
        const loadedDoc = await getOrLoadPdfDocument(docFileUrl);
        if (isAborted() || startJobId !== pdfRenderJobCounter) {
          return "cancelled";
        }
        page1 = await loadedDoc.getPage(1);
        if (isAborted() || startJobId !== pdfRenderJobCounter) {
          return "cancelled";
        }
        targetPage = Math.min(Math.max(1, parseInt(pageNo, 10) || 1), loadedDoc.numPages);
        const targetPageObj = targetPage === 1 ? page1 : await loadedDoc.getPage(targetPage);
        if (isAborted() || startJobId !== pdfRenderJobCounter) {
          return "cancelled";
        }

        const targetScale = pdfAutoFitMode
          ? computePdfFitWidthScale(page1, pdfjsContainer)
          : currentPdfScale;

        stagedCanvasRef = document.createElement("canvas");
        stagedCanvasRef.className = "pdf-page-canvas";
        stagedTextLayerRef = document.createElement("div");
        stagedTextLayerRef.className = "textLayer pdf-text-layer";

        const renderRes = await renderPdfPageToTargets(targetPageObj, {
          scale: targetScale,
          canvas: stagedCanvasRef,
          textLayer: stagedTextLayerRef,
          cancelSignal,
          expectedJobId: startJobId,
          offscreen: true,
        });

        // Re-check cancelSignal & pdfRenderJobCounter right before committing the swap!
        if (!renderRes || renderRes.status === "cancelled" || isAborted() || startJobId !== pdfRenderJobCounter) {
          disposeStagedPdfPage(stagedCanvasRef, stagedTextLayerRef);
          stagedCanvasRef = null;
          stagedTextLayerRef = null;
          return "cancelled";
        }
        if (renderRes.status !== "ok") {
          disposeStagedPdfPage(stagedCanvasRef, stagedTextLayerRef);
          stagedCanvasRef = null;
          stagedTextLayerRef = null;
          console.warn(`[PDF.js] Off-DOM live render failed for page ${targetPage}:`, renderRes.error);
          return false;
        }

        const preparedPage = {
          pageNo: targetPage,
          canvas: stagedCanvasRef,
          textLayer: stagedTextLayerRef,
          viewport: renderRes.viewport,
          textContent: renderRes.textContent,
          textDivs: renderRes.textDivs,
        };
        stagedCanvasRef = null;
        stagedTextLayerRef = null;

        // ---- SINGLE SYNCHRONOUS ATOMIC SWAP (NO awaits between DOM/state updates!) ----
        isPdfjsRendering = true;
        myJobId = ++pdfRenderJobCounter;
        cancelAllPdfPageRenders();
        clearActivePdfHighlights();
        if (pdfAgentOverlay && typeof pdfAgentOverlay.clearLiveOverlays === "function") {
          pdfAgentOverlay.clearLiveOverlays();
        }
        if (pdfWrapper) {
          pdfWrapper.style.display = "none";
          if (pdfFrame && pdfFrame.src !== "about:blank") {
            pdfFrame.src = "about:blank";
          }
        }
        if (mdViewer) mdViewer.style.display = "none";
        if (pdfjsContainer) pdfjsContainer.style.display = "block";
        if (pdfjsToolbar) pdfjsToolbar.style.display = "flex";

        currentPdfUrl = docFileUrl;
        currentPdfDocId = extractDocIdFromPdfUrl(docFileUrl);
        const matchedDocMeta = currentPdfDocId ? resolveTargetDocument(currentPdfDocId) : null;
        currentPdfDocName = (matchedDocMeta && (matchedDocMeta.title || matchedDocMeta.name)) || currentPdfDocId || null;
        currentPdfSha256 = /[?&]sha256=([a-f0-9]{64})\b/i.exec(docFileUrl)?.[1] ||
          matchedDocMeta?.document_sha256 || matchedDocMeta?.sha256 || null;
        currentPdfDoc = loadedDoc;
        pdfDocToUse = loadedDoc;
        currentPdfScale = targetScale;
        syncPdfFitWidthButton();

        needMountStack = true;
        const baseViewport = page1.getViewport({ scale: currentPdfScale });
        mountPdfPagesStack(pdfDocToUse, docFileUrl, baseViewport, currentPdfScale, myJobId, currentPdfDocId, {
          preparedPage,
        });
        renderedSlot = pdfPageSlots.get(targetPage) || null;
      } else {
        if (isDocChange) {
          const isCached = pdfDocCache.has(docFileUrl);
          if (!isCached) {
            const pagesStack = document.getElementById("pdfPagesStack");
            const page1Wrapper = document.getElementById("pdfPageWrapper");
            if (pagesStack && page1Wrapper) {
              Array.from(pagesStack.children).forEach(child => {
                if (child !== page1Wrapper) child.remove();
              });
            }
            const initCtx = canvas.getContext("2d");
            if (initCtx) initCtx.clearRect(0, 0, canvas.width, canvas.height);
            textLayerDiv.innerHTML = "";
            const highlightLayer = document.getElementById("pdfHighlightLayer");
            if (highlightLayer) highlightLayer.innerHTML = "";
            const indicator = document.getElementById("pdfPageIndicator");
            if (indicator) indicator.textContent = "Đang tải...";
          }
          currentPdfDoc = null;
          pdfPageSlots.clear();
          renderedPdfUrl = null;
          renderedPdfScale = null;
          highlightedPdfPage = null;

          const loadedDoc = await getOrLoadPdfDocument(docFileUrl);
          if (isAborted()) {
            if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
            return "cancelled";
          }
          if (myJobId !== pdfRenderJobCounter) return true;
          currentPdfUrl = docFileUrl;
          currentPdfDocId = extractDocIdFromPdfUrl(docFileUrl);
          const matchedDocMeta = currentPdfDocId ? resolveTargetDocument(currentPdfDocId) : null;
          currentPdfDocName = (matchedDocMeta && (matchedDocMeta.title || matchedDocMeta.name)) || currentPdfDocId || null;
          currentPdfSha256 = /[?&]sha256=([a-f0-9]{64})\b/i.exec(docFileUrl)?.[1] ||
            matchedDocMeta?.document_sha256 || matchedDocMeta?.sha256 || null;
          currentPdfDoc = loadedDoc;
          pdfDocToUse = loadedDoc;
        }

        if (isAborted()) {
          if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
          return "cancelled";
        }

        targetPage = Math.min(Math.max(1, parseInt(pageNo, 10) || 1), pdfDocToUse.numPages);

        if (!isLiveSync) {
          // Make container visible before measuring fit-width scale
          if (pdfjsContainer) pdfjsContainer.style.display = "block";
          if (pdfjsToolbar) pdfjsToolbar.style.display = "flex";
        }

        page1 = await pdfDocToUse.getPage(1);
        if (isAborted()) {
          if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
          return "cancelled";
        }
        if (myJobId !== pdfRenderJobCounter) return isLiveSync ? "cancelled" : true;

        const targetScale = pdfAutoFitMode
          ? computePdfFitWidthScale(page1, pdfjsContainer)
          : currentPdfScale;

        needMountStack =
          forceRebuild ||
          renderedPdfUrl !== docFileUrl ||
          pdfPageSlots.size !== pdfDocToUse.numPages ||
          Math.abs((renderedPdfScale || 0) - targetScale) > 0.005;

        if (isLiveSync && needMountStack) {
          const targetPageObj = targetPage === 1 ? page1 : await pdfDocToUse.getPage(targetPage);
          if (isAborted() || myJobId !== pdfRenderJobCounter) {
            if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
            return "cancelled";
          }
          stagedCanvasRef = document.createElement("canvas");
          stagedCanvasRef.className = "pdf-page-canvas";
          stagedTextLayerRef = document.createElement("div");
          stagedTextLayerRef.className = "textLayer pdf-text-layer";
          const renderRes = await renderPdfPageToTargets(targetPageObj, {
            scale: targetScale,
            canvas: stagedCanvasRef,
            textLayer: stagedTextLayerRef,
            cancelSignal,
            expectedJobId: myJobId,
            offscreen: true,
          });
          if (!renderRes || renderRes.status === "cancelled" || isAborted() || myJobId !== pdfRenderJobCounter) {
            disposeStagedPdfPage(stagedCanvasRef, stagedTextLayerRef);
            stagedCanvasRef = null;
            stagedTextLayerRef = null;
            if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
            return "cancelled";
          }
          if (renderRes.status !== "ok") {
            disposeStagedPdfPage(stagedCanvasRef, stagedTextLayerRef);
            stagedCanvasRef = null;
            stagedTextLayerRef = null;
            console.warn(`[PDF.js] Off-DOM live rebuild failed for page ${targetPage}:`, renderRes.error);
            if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
            return false;
          }
          const preparedPage = {
            pageNo: targetPage,
            canvas: stagedCanvasRef,
            textLayer: stagedTextLayerRef,
            viewport: renderRes.viewport,
            textContent: renderRes.textContent,
            textDivs: renderRes.textDivs,
          };
          stagedCanvasRef = null;
          stagedTextLayerRef = null;

          if (!forceRebuild) {
            myJobId = ++pdfRenderJobCounter;
          }
          if (pdfjsContainer) pdfjsContainer.style.display = "block";
          if (pdfjsToolbar) pdfjsToolbar.style.display = "flex";
          currentPdfScale = targetScale;
          syncPdfFitWidthButton();
          const baseViewport = page1.getViewport({ scale: currentPdfScale });
          mountPdfPagesStack(pdfDocToUse, docFileUrl, baseViewport, currentPdfScale, myJobId, currentPdfDocId, {
            preparedPage,
          });
          renderedSlot = pdfPageSlots.get(targetPage) || null;
        } else {
          if (pdfjsContainer) pdfjsContainer.style.display = "block";
          if (pdfjsToolbar) pdfjsToolbar.style.display = "flex";
          currentPdfScale = targetScale;
          syncPdfFitWidthButton();

          if (needMountStack) {
            if (!isDocChange && !forceRebuild) {
              myJobId = ++pdfRenderJobCounter;
            }
            const baseViewport = page1.getViewport({ scale: currentPdfScale });
            mountPdfPagesStack(pdfDocToUse, docFileUrl, baseViewport, currentPdfScale, myJobId, currentPdfDocId);
          }

          if (isAborted() || myJobId !== pdfRenderJobCounter) {
            if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
            return isAborted() || isLiveSync ? "cancelled" : true;
          }

          if (isLiveSync) {
            // Same-doc live sync: ensure target page finishes rendering BEFORE updating page/title/scroll/highlights
            renderedSlot = await ensurePdfPageRendered(targetPage, myJobId, cancelSignal);
            if (isAborted() || myJobId !== pdfRenderJobCounter) {
              if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
              return "cancelled";
            }
            if (!renderedSlot) {
              if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
              return false;
            }
          }
        }
      }

      // Clear any previous page's citation highlights cleanly before updating highlight state
      clearActivePdfHighlights();
      // Navigation may clamp an obsolete page number. Never transfer its quote
      // or evidence boxes to the nearest page after clamping.
      if (Number(pageNo) !== targetPage) hasCitationOverlay = false;
      if (!isLiveSync) pdfAgentOverlay?.clearCursor();
      currentPdfPage = targetPage;
      currentHighlightPhrase = hasCitationOverlay ? highlightText : null;
      currentHighlightRegions = hasCitationOverlay && Array.isArray(regions) ? regions : [];
      currentFigureBox = hasCitationOverlay ? (figureBox || null) : null;
      highlightedPdfPage = hasCitationOverlay ? targetPage : null;

      // Update toolbar indicators immediately
      const pageInd = document.getElementById("pdfPageIndicator");
      if (pageInd) pageInd.textContent = `Trang ${currentPdfPage} / ${pdfDocToUse.numPages}`;
      const zoomInd = document.getElementById("pdfZoomIndicator");
      if (zoomInd) zoomInd.textContent = `${Math.round(currentPdfScale * 100)}%`;

      // Synchronously update sidecar header (title, download link, external link, selectedDocId) in the same turn
      if (typeof onSwapCommit === "function") {
        onSwapCommit(currentPdfPage);
      }

      // Scroll target page slot into view inside the full scrollable document
      const targetSlot = pdfPageSlots.get(targetPage);
      if (pdfjsContainer && targetSlot) {
        const targetTop = targetPage === 1 && !hasCitationOverlay ? 0 : Math.max(0, targetSlot.wrapper.offsetTop - 12);
        if (!needMountStack && hasCitationOverlay && typeof pdfjsContainer.scrollTo === "function") {
          pdfjsContainer.scrollTo({ top: targetTop, behavior: "smooth" });
        } else {
          pdfjsContainer.scrollTop = targetTop;
        }
      }

      // Ensure target page is rendered right away (instant 0ms if already rendered in stack!)
      if (!isLiveSync) {
        renderedSlot = await ensurePdfPageRendered(targetPage, myJobId, cancelSignal);
        if (isAborted()) {
          if (myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
          return "cancelled";
        }
        if (myJobId !== pdfRenderJobCounter) return true;
      }

      // Apply exact yellow citation highlight ribbons / figure frame if navigating to a citation
      let scrollTarget = null;
      if (hasCitationOverlay && renderedSlot) {
        const overlayRes = applyCitationOverlayOnSlot(
          renderedSlot,
          targetPage,
          currentHighlightPhrase,
          currentHighlightRegions,
          currentFigureBox
        );
        scrollTarget = overlayRes.scrollTarget;
      }

      // Warm adjacent page(s) smoothly in background so scrolling feels completely instantaneous
      if (targetPage + 1 <= pdfDocToUse.numPages) {
        ensurePdfPageRendered(targetPage + 1, myJobId);
      }
      if (targetPage > 1) {
        ensurePdfPageRendered(targetPage - 1, myJobId);
      }

      // Scroll ONLY #pdfjsContainer to highlight box/span (never shift outer header scroll)
      if (scrollTarget) {
        setTimeout(() => {
          if (isAborted() || myJobId !== pdfRenderJobCounter) return;
          try {
            if (pdfjsContainer) {
              const cRect = pdfjsContainer.getBoundingClientRect();
              const tRect = scrollTarget.getBoundingClientRect();
              const targetTop = pdfjsContainer.scrollTop + (tRect.top - cRect.top) - (pdfjsContainer.clientHeight / 2) + (tRect.height / 2);
              pdfjsContainer.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
            } else {
              scrollTarget.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
            }
          } catch (_) {}
          if (pdfAgentOverlay) {
            const cMeta = pendingPdfCitationCursor;
            pendingPdfCitationCursor = null;
            pdfAgentOverlay.pointAtCitation({
              pageNo: targetPage,
              scrollTarget,
              agentLabel: cMeta?.agentLabel || "Reader • Trích dẫn",
              actionText: cMeta?.actionText || `Đối chiếu Trang ${targetPage}`,
              color: cMeta?.color || "#004ac6",
            });
          }
        }, 60);
      } else if (hasCitationOverlay && pdfAgentOverlay) {
        const cMeta = pendingPdfCitationCursor;
        pendingPdfCitationCursor = null;
        pdfAgentOverlay.pointAtCitation({
          pageNo: targetPage,
          scrollTarget: null,
          agentLabel: cMeta?.agentLabel || "Reader • Trích dẫn",
          actionText: cMeta?.actionText || `Đối chiếu Trang ${targetPage}`,
          color: cMeta?.color || "#004ac6",
        });
      }

      isPdfjsRendering = false;
      return true;
    } catch (err) {
      if (stagedCanvasRef || stagedTextLayerRef) {
        disposeStagedPdfPage(stagedCanvasRef, stagedTextLayerRef);
        stagedCanvasRef = null;
        stagedTextLayerRef = null;
      }
      if (isAborted() || (deferLiveSwap && startJobId !== pdfRenderJobCounter)) {
        if (!deferLiveSwap && myJobId === pdfRenderJobCounter) isPdfjsRendering = false;
        return "cancelled";
      }
      if (isLiveSync && myJobId !== pdfRenderJobCounter) {
        return "cancelled";
      }
      if (err && err.name === "RenderingCancelledException") {
        return isLiveSync ? false : true;
      }
      if (myJobId !== pdfRenderJobCounter) {
        return true;
      }
      console.warn("Failed to render page with PDF.js:", err);
      if (!deferLiveSwap) {
        isPdfjsRendering = false;
      }
      if (!currentPdfDoc) {
        currentPdfUrl = null;
        currentPdfDocId = null;
        currentPdfDocName = null;
      }
      if (!isLiveSync || typeof window.pdfjsLib === "undefined") {
        if (pdfjsContainer) pdfjsContainer.style.display = "none";
        if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
        if (pdfWrapper) pdfWrapper.style.display = "block";
      }
      return false;
    }
  }

  function multiplyPdfTransform(m1, m2) {
    return [
      m1[0] * m2[0] + m1[2] * m2[1],
      m1[1] * m2[0] + m1[3] * m2[1],
      m1[0] * m2[2] + m1[2] * m2[3],
      m1[1] * m2[2] + m1[3] * m2[3],
      m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
      m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    ];
  }

  function buildPdfHighlightItems(textLayerDiv, { textContent = null, textDivs = null, viewport = null, pageWrapper = null, scale = 1.0 } = {}) {
    const allSpans = Array.isArray(textDivs) && textDivs.length
      ? textDivs
      : Array.from(textLayerDiv.querySelectorAll("span"));
    const wrapRect = pageWrapper ? pageWrapper.getBoundingClientRect() : textLayerDiv.getBoundingClientRect();
    const hasWrapRect = Boolean(wrapRect && wrapRect.width > 0 && wrapRect.height > 0);
    const items = [];

    if (textContent && Array.isArray(textContent.items) && viewport && Array.isArray(viewport.transform)) {
      let spanCursor = 0;
      for (const rawItem of textContent.items) {
        if (!rawItem || typeof rawItem.str !== "string" || !rawItem.str.length) continue;
        let linkedSpan = null;
        for (let probe = spanCursor; probe < Math.min(allSpans.length, spanCursor + 8); probe++) {
          if (allSpans[probe] && allSpans[probe].textContent === rawItem.str) {
            linkedSpan = allSpans[probe];
            spanCursor = probe + 1;
            break;
          }
        }
        if (!rawItem.str.trim()) continue;

        let left = 0;
        let top = 0;
        let right = 0;
        let bottom = 0;
        let baseline = 0;
        let fontHeight = 10 * scale;
        let usedPdfCoords = false;

        if (Array.isArray(rawItem.transform) && rawItem.transform.length >= 6) {
          const tx = multiplyPdfTransform(viewport.transform, rawItem.transform);
          const [a, b, c, d, vx, vy] = tx;
          const angle = Math.atan2(b, a);
          const fh = Math.hypot(c, d) || Math.hypot(a, b) || (Number(rawItem.height) ? Number(rawItem.height) * viewport.scale : 0) || (10 * viewport.scale);
          fontHeight = Math.max(4, fh);
          if (Math.abs(angle) < 0.08 && Number(rawItem.width) > 0) {
            left = vx;
            right = vx + Number(rawItem.width) * viewport.scale;
            top = vy - fontHeight * 0.82;
            bottom = vy + fontHeight * 0.20;
            baseline = vy;
            usedPdfCoords = true;
          }
        }

        if (!usedPdfCoords && linkedSpan && hasWrapRect) {
          const r = linkedSpan.getBoundingClientRect();
          if (r && r.width > 0 && r.height > 0) {
            left = r.left - wrapRect.left;
            top = r.top - wrapRect.top;
            right = r.right - wrapRect.left;
            bottom = r.bottom - wrapRect.top;
            fontHeight = Math.max(4, r.height);
            baseline = bottom - fontHeight * 0.18;
            usedPdfCoords = true;
          }
        }
        if (!usedPdfCoords) continue;

        items.push({
          idx: items.length,
          str: rawItem.str,
          text: rawItem.str.trim(),
          span: linkedSpan,
          left,
          top,
          right,
          bottom,
          width: Math.max(0.5, right - left),
          baseline,
          fontHeight,
        });
      }
      if (items.length > 0) return items;
    }

    // Fallback when textContent/viewport is absent (DOM spans only)
    for (const sp of allSpans) {
      if (!sp) continue;
      const str = sp.textContent || "";
      if (!str.trim()) continue;
      let left = parseFloat(sp.style?.left || "0") || sp.offsetLeft || 0;
      let top = parseFloat(sp.style?.top || "0") || sp.offsetTop || 0;
      let width = sp.offsetWidth || Math.max(8, str.length * 5.5 * scale);
      let height = sp.offsetHeight || Math.max(10, 11 * scale);
      if (hasWrapRect && typeof sp.getBoundingClientRect === "function") {
        const r = sp.getBoundingClientRect();
        if (r && r.width > 0 && r.height > 0) {
          left = r.left - wrapRect.left;
          top = r.top - wrapRect.top;
          width = r.width;
          height = r.height;
        }
      }
      items.push({
        idx: items.length,
        str,
        text: str.trim(),
        span: sp,
        left,
        top,
        right: left + width,
        bottom: top + height,
        width: Math.max(0.5, width),
        baseline: top + height * 0.82,
        fontHeight: Math.max(4, height),
      });
    }
    return items;
  }

  function sortAndTagColumnsForPdfItems(items, viewportWidth = 800, pdfScale = 1.0, { forceSingleColumn = false } = {}) {
    if (!Array.isArray(items) || items.length < 2) {
      if (Array.isArray(items)) items.forEach((it, idx) => { it.colBand = 0; it.idx = idx; });
      return items || [];
    }
    const maxR = items.reduce((m, it) => Math.max(m, it.right || 0), 0);
    const W = Math.max(viewportWidth || 0, maxR, 200);
    const lineTol = Math.max(4.0, 4.6 * pdfScale);

    const groupVisualRows = (arr) => {
      const byY = [...arr].sort((a, b) => (a.baseline - b.baseline) || (a.left - b.left));
      const rows = [];
      for (const it of byY) {
        const last = rows[rows.length - 1];
        if (last && Math.abs(last.baseline - it.baseline) <= lineTol) {
          last.items.push(it);
        } else {
          rows.push({ baseline: it.baseline, items: [it] });
        }
      }
      // Re-attach tiny orphan math subscripts/superscripts (e.g. β1, β2, pt, 10−8) to their host visual row
      const merged = [];
      for (let i = 0; i < rows.length; i++) {
        const r = rows[i];
        const allSmallScripts = r.items.length > 0 && r.items.every(it => String(it.str || "").trim().length <= 4);
        let attached = false;
        if (allSmallScripts) {
          const maxScriptFh = r.items.reduce((m, it) => Math.max(m, it.fontHeight || 6), 0);
          const candidates = [];
          if (merged.length > 0) candidates.push(merged[merged.length - 1]);
          if (i + 1 < rows.length) candidates.push(rows[i + 1]);
          let bestHost = null;
          let bestDy = Infinity;
          for (const host of candidates) {
            const hostFh = host.items.reduce((m, it) => Math.max(m, it.fontHeight || 10), 0);
            if (maxScriptFh > hostFh * 0.84) continue;
            const dy = r.baseline - host.baseline;
            if (dy >= -hostFh * 0.62 && dy <= hostFh * 0.52 && Math.abs(dy) < bestDy) {
              const allHorizNear = r.items.every(sc =>
                host.items.some(hi => sc.left >= hi.left - hostFh * 0.6 && sc.left <= hi.right + hostFh * 1.4)
              );
              if (allHorizNear) {
                bestDy = Math.abs(dy);
                bestHost = host;
              }
            }
          }
          if (bestHost) {
            bestHost.items.push(...r.items);
            attached = true;
          }
        }
        if (!attached) merged.push(r);
      }
      for (const r of merged) r.items.sort((a, b) => a.left - b.left);
      return merged;
    };

    const sortReadingBlock = (arr) => {
      if (arr.length <= 1) return arr;
      const rows = groupVisualRows(arr);
      const out = [];
      for (const r of rows) out.push(...r.items);
      return out;
    };

    if (forceSingleColumn) {
      const ordered = sortReadingBlock(items);
      ordered.forEach((it, idx) => { it.colBand = 0; it.idx = idx; });
      return ordered;
    }

    const allRows = groupVisualRows(items);

    // Detect tabular rows (numeric multi-column tables or wide multi-cell headers) so tables are NEVER sliced in half!
    const isTabularRow = (r) => {
      if (!r || r.items.length < 3) return false;
      let wideGaps = 0;
      let numericCells = 0;
      for (let i = 0; i < r.items.length; i++) {
        const it = r.items[i];
        const s = String(it.str || "").trim();
        if (/(?:^|\s)[+−-]?\d+(?:[.,]\d+)?%?(?:\s|$)/.test(s) && /\d/.test(s)) {
          numericCells += 1;
        }
        if (i > 0) {
          const prev = r.items[i - 1];
          const fh = Math.max(prev.fontHeight || 10, it.fontHeight || 10);
          if (it.left - prev.right > fh * 1.45) wideGaps += 1;
        }
      }
      return (wideGaps >= 3) || (numericCells >= 3 && wideGaps >= 2);
    };
    const rowIsTable = allRows.map(isTabularRow);

    // Probe vertical gutter (including asymmetric left metadata sidebars 0.28..0.42 AND standard 2-col 0.42..0.60)
    // while ignoring tabular rows so wide multi-column tables stay in horizontal row-by-row order!
    let bestGutter = null;
    let bestScore = 0;
    let bestSplitBaselines = [];
    for (let frac = 0.28; frac <= 0.60; frac += 0.015) {
      const gx = W * frac;
      const isSidebarProbe = frac < 0.42;
      const alignedSplitRows = [];
      const leftOnlyRows = [];
      const rightOnlyRows = [];
      const nonSplitBaselines = [];
      for (let ri = 0; ri < allRows.length; ri++) {
        if (rowIsTable[ri]) continue;
        const r = allRows[ri];
        let straddles = false;
        let maxLeftRight = -Infinity;
        let minLeftLeft = Infinity;
        let minRightLeft = Infinity;
        let maxRightRight = -Infinity;
        let fhSum = 0;
        for (const it of r.items) {
          fhSum += it.fontHeight || (10 * pdfScale);
          if (it.left < gx - 2.0 * pdfScale && it.right > gx + 2.0 * pdfScale) {
            straddles = true;
            break;
          }
          if (it.right <= gx + 2.5 * pdfScale) {
            if (it.right > maxLeftRight) maxLeftRight = it.right;
            if (it.left < minLeftLeft) minLeftLeft = it.left;
          } else {
            if (it.left < minRightLeft) minRightLeft = it.left;
            if (it.right > maxRightRight) maxRightRight = it.right;
          }
        }
        if (straddles) {
          nonSplitBaselines.push(r.baseline);
          continue;
        }
        const hasLeft = Number.isFinite(maxLeftRight);
        const hasRight = Number.isFinite(minRightLeft);
        if (hasLeft && hasRight) {
          const gap = minRightLeft - maxLeftRight;
          const medianFh = fhSum / Math.max(1, r.items.length);
          const leftSpan = maxLeftRight - minLeftLeft;
          const rightSpan = maxRightRight - minRightLeft;
          const minGutterGap = isSidebarProbe
            ? Math.max(11.0 * pdfScale, medianFh * 1.2)
            : Math.max(8.5 * pdfScale, medianFh * 0.95);
          const minLeftW = isSidebarProbe ? W * 0.08 : W * 0.14;
          const minRightW = isSidebarProbe ? W * 0.26 : W * 0.14;
          if (gap >= minGutterGap && leftSpan >= minLeftW && rightSpan >= minRightW) {
            alignedSplitRows.push(r);
          } else if (gap < Math.max(7.5 * pdfScale, medianFh * 0.82)) {
            nonSplitBaselines.push(r.baseline);
          }
        } else if (hasLeft && (maxLeftRight - minLeftLeft) >= (isSidebarProbe ? W * 0.08 : W * 0.12) && maxLeftRight <= gx - 2.5 * pdfScale) {
          leftOnlyRows.push(r);
        } else if (hasRight && (maxRightRight - minRightLeft) >= (isSidebarProbe ? W * 0.24 : W * 0.12) && minRightLeft >= gx + 2.5 * pdfScale) {
          rightOnlyRows.push(r);
        }
      }
      // Count vertically overlapping left-only / right-only rows (handles baseline shifts caused by equations/figures!)
      const peerTol = 32 * pdfScale;
      const pairedLeft = leftOnlyRows.filter(l =>
        rightOnlyRows.some(r => Math.abs(r.baseline - l.baseline) <= peerTol) ||
        alignedSplitRows.some(r => Math.abs(r.baseline - l.baseline) <= peerTol)
      );
      const pairedRight = rightOnlyRows.filter(r =>
        leftOnlyRows.some(l => Math.abs(l.baseline - r.baseline) <= peerTol) ||
        alignedSplitRows.some(l => Math.abs(l.baseline - r.baseline) <= peerTol)
      );
      const splitBaselines = [
        ...alignedSplitRows.map(r => r.baseline),
        ...pairedLeft.map(r => r.baseline),
        ...pairedRight.map(r => r.baseline),
      ];
      if (!splitBaselines.length) continue;
      const bandMinY = Math.min(...splitBaselines);
      const bandMaxY = Math.max(...splitBaselines);
      const inBandCrossings = nonSplitBaselines.filter(y => y >= bandMinY - 4 * pdfScale && y <= bandMaxY + 4 * pdfScale).length;
      const effectiveSplitCount = alignedSplitRows.length + Math.min(pairedLeft.length, pairedRight.length);
      const minSplitNeeded = isSidebarProbe ? 6 : (inBandCrossings === 0 ? 5 : 8);
      if (effectiveSplitCount >= minSplitNeeded && effectiveSplitCount >= inBandCrossings * 2.0) {
        const centralityBonus = isSidebarProbe ? 0 : 8;
        const score = effectiveSplitCount * 3 - inBandCrossings * 5 + centralityBonus;
        if (score > bestScore) {
          bestScore = score;
          bestGutter = gx;
          bestSplitBaselines = splitBaselines;
        }
      }
    }

    if (bestGutter === null) {
      // Single-column page: keep clean visual reading order so PDF stream quirks never break quotes or tables
      const ordered = sortReadingBlock(items);
      ordered.forEach((it, idx) => { it.colBand = 0; it.idx = idx; });
      return ordered;
    }

    // Genuine 2-column layout: determine vertical Y band where split columns actually occur
    let splitMinY = Infinity;
    let splitMaxY = -Infinity;
    for (const y of bestSplitBaselines) {
      if (y < splitMinY) splitMinY = y;
      if (y > splitMaxY) splitMaxY = y;
    }
    if (!Number.isFinite(splitMinY)) {
      const ordered = sortReadingBlock(items);
      ordered.forEach((it, idx) => { it.colBand = 0; it.idx = idx; });
      return ordered;
    }

    // Detect full-width spanning rows (e.g. wide titles/tables/abstracts sitting inside or above/below the 2-col body)
    const topZone = [];
    const leftCol = [];
    const rightCol = [];
    const bottomZone = [];
    for (let ri = 0; ri < allRows.length; ri++) {
      const r = allRows[ri];
      const rowStraddles = rowIsTable[ri] || r.items.some(it => it.left < bestGutter - 4 * pdfScale && it.right > bestGutter + 4 * pdfScale);
      const rowBridge = !rowStraddles && (() => {
        let maxLR = -Infinity;
        let minRL = Infinity;
        let fhSum = 0;
        for (const it of r.items) {
          fhSum += it.fontHeight || (10 * pdfScale);
          if (it.right <= bestGutter + 2.5 * pdfScale) maxLR = Math.max(maxLR, it.right);
          else minRL = Math.min(minRL, it.left);
        }
        return Number.isFinite(maxLR) && Number.isFinite(minRL) && (minRL - maxLR) < Math.max(7.5 * pdfScale, (fhSum / Math.max(1, r.items.length)) * 0.82);
      })();

      if (r.baseline < splitMinY - 10 * pdfScale) {
        for (const it of r.items) { it.colBand = 0; topZone.push(it); }
      } else if (r.baseline > splitMaxY + 26 * pdfScale) {
        for (const it of r.items) { it.colBand = 0; bottomZone.push(it); }
      } else if (rowStraddles || rowBridge) {
        const dest = r.baseline < (splitMinY + splitMaxY) / 2 ? topZone : bottomZone;
        for (const it of r.items) { it.colBand = 0; dest.push(it); }
      } else {
        for (const it of r.items) {
          if ((it.left + it.right) / 2 < bestGutter) {
            it.colBand = 1;
            leftCol.push(it);
          } else {
            it.colBand = 2;
            rightCol.push(it);
          }
        }
      }
    }

    const ordered = [
      ...sortReadingBlock(topZone),
      ...sortReadingBlock(leftCol),
      ...sortReadingBlock(rightCol),
      ...sortReadingBlock(bottomZone),
    ];
    ordered.forEach((it, idx) => { it.idx = idx; });
    return ordered;
  }

  // Keep case, accents, numbers, signs, units, and semantic punctuation. Only
  // undo typography that does not affect the content of a scientific claim.
  function normalizePdfPassage(text) {
    return text
      .normalize("NFC")
      .replace(/[\uFB00-\uFB06]/gu, ch => ch.normalize("NFKC"))
      .replace(/\u00AD/gu, "")
      .replace(/[\u2018\u2019]/gu, "'")
      .replace(/[\u201C\u201D]/gu, "\"")
      .replace(/\u000F/gu, "ϵ")
      .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/gu, " ")
      .replace(/\s+/gu, " ")
      .replace(/(\p{L})-\s+(\p{Ll})/gu, "$1-$2")
      .replace(/(\d),\s+(\d{3})(?!\d)/gu, "$1,$2")
      .replace(/\[([+−-]?\d+(?:[.,]\d+)?),\s+([+−-]?\d+(?:[.,]\d+)?)\]/gu, "[$1,$2]");
  }

  function stripSyntheticMdTable(text) {
    if (!text.startsWith("|") || !/\|\s*:?-{3,}:?\s*\|/u.test(text)) return null;
    const cleaned = text
      .replace(/\|(?:\s*:?-{3,}:?\s*\|)+/gu, " ")
      .split("|")
      .map(cell => cell.trim())
      .filter(cell => cell && !/^Col_\d+$/i.test(cell))
      .join(" ")
      .replace(/\s+/gu, " ")
      .trim();
    return cleaned.length >= 24 ? cleaned : null;
  }

  function pdfTableQuery(text) {
    // A Markdown separator distinguishes a header from data, even after an
    // event flattened the newlines. Never match an arbitrary subset of cells.
    const separator = /\|(?:\s*:?-{3,}:?\s*\|){2,}/u.exec(text);
    const body = separator ? text.slice(separator.index + separator[0].length) : text;
    if (!body.trim().startsWith("|") || !body.trim().endsWith("|")) return null;
    const cells = body.split("|").map(cell => cell.trim()).filter(Boolean);
    if (cells.length < 3 || cells.filter(cell => /\d/u.test(cell)).length < 2) return null;
    return cells.join(" ");
  }

  function tokenizePdfItems(items, { table = false, preserveHyphen = false } = {}) {
    const positions = [];
    let pageText = "";
    items.forEach((it, index) => {
      if (!it.str) return;
      const prev = items[index - 1];
      if (prev) {
        const gap = it.left - prev.right;
        const dy = it.baseline - prev.baseline;
        const fh = Math.max(prev.fontHeight, it.fontHeight);
        const inline = Math.abs(dy) < 0.56 * fh;
        const numericCell = /^(?:[+−-]?\d|[+−-]$)/u.test(it.str.trim()) || /\d/u.test(prev.str);
        const cellBoundary = table && (numericCell || gap < 10 * fh) && gap < 10 * fh;
        const hardSeparated = it.colBand !== prev.colBand ||
          (inline ? gap > 1.6 * fh && !cellBoundary : dy <= 0);
        const paraSeparated = !hardSeparated && !inline && dy > (table ? 3.5 : 2.3) * fh;
        const isSmallScript = inline && it.fontHeight < prev.fontHeight * 0.84 && it.str.trim().length <= 3;
        const mathJoin = inline && gap < 0.45 * fh && (
          isSmallScript ||
          (/^[.,]/u.test(it.str) && /\d$/u.test(pageText)) ||
          (/^\d/u.test(it.str) && /(?:[−+]|[0-9][.,])$/u.test(pageText)) ||
          (/^[−+]/u.test(it.str) && /[[(]$/u.test(pageText))
        );
        // Hard barriers (\0) never bridge across columns or horizontal gutters.
        // Same-column vertical paragraph/header breaks (\u0001) may be bridged only for long verified quotes.
        if (hardSeparated) {
          pageText += "\0";
          positions.push(null);
        } else if (paraSeparated) {
          pageText += "\u0001";
          positions.push(null);
        } else if (!inline && /\p{L}-$/u.test(pageText) && /^\p{Ll}/u.test(it.str)) {
          if (!preserveHyphen) {
            pageText = pageText.slice(0, -1);
            positions.pop();
          }
        } else if (!mathJoin && !pageText.endsWith(" ") && !/^\s/u.test(it.str) &&
                   !(inline && gap < fh * 0.13 && gap > -fh * 0.5)) {
          pageText += " ";
          positions.push(null);
        }
      }
      for (const group of it.str.matchAll(/\P{M}\p{M}*|\p{M}/gu)) {
        const char = normalizePdfPassage(group[0]);
        if (char === " " && pageText.endsWith(" ")) continue;
        pageText += char;
        for (let j = 0; j < char.length; j++) positions.push([index, group.index, group.index + group[0].length]);
      }
    });
    return { pageText, positions };
  }

  function computeSubItemPdfRect(item, charStart, charEnd) {
    const str = item.str || "";
    const len = str.length;
    if (!len) {
      return { left: item.left, top: item.top, right: item.right, bottom: item.bottom, baseline: item.baseline, fontHeight: item.fontHeight };
    }
    const leadWs = str.length - str.trimStart().length;
    const trailEnd = str.trimEnd().length;
    const cs = Math.max(0, Math.min(len, charStart));
    const ce = Math.max(cs, Math.min(len, charEnd));

    // Full item coverage -> exact PDF-engine box (0.0px drift!) unless large padding whitespace surrounds the text
    if (cs <= leadWs && ce >= trailEnd && leadWs <= 1 && (len - trailEnd) <= 1) {
      return { left: item.left, top: item.top, right: item.right, bottom: item.bottom, baseline: item.baseline, fontHeight: item.fontHeight };
    }

    // Sub-item partial match -> project proportional DOM Range measurement onto exact PDF horizontal bounds
    let f0 = cs / len;
    let f1 = ce / len;
    if (item.span && item.span.firstChild && item.span.firstChild.nodeType === Node.TEXT_NODE) {
      const tn = item.span.firstChild;
      if (tn.length >= ce && cs < ce && typeof document.createRange === "function") {
        try {
          const fullRect = item.span.getBoundingClientRect();
          if (fullRect && fullRect.width > 1) {
            const rng = document.createRange();
            rng.setStart(tn, cs);
            rng.setEnd(tn, ce);
            const subRect = rng.getBoundingClientRect();
            if (subRect && subRect.width > 0.5) {
              const pf0 = Math.max(0, Math.min(1, (subRect.left - fullRect.left) / fullRect.width));
              const pf1 = Math.max(pf0, Math.min(1, (subRect.right - fullRect.left) / fullRect.width));
              if (pf1 - pf0 > 0.005) {
                f0 = pf0;
                f1 = pf1;
              }
            }
          }
        } catch (_) {}
      }
    }

    const left = item.left + f0 * item.width;
    const right = item.left + Math.max(f1, f0 + 0.01) * item.width;
    return {
      left,
      top: item.top,
      right: Math.max(left + 2, right),
      bottom: item.bottom,
      baseline: item.baseline,
      fontHeight: item.fontHeight,
    };
  }

  function mergeLineHighlightRects(rects, viewport, pdfScale = 1.0, { maxHorizontalGap = null } = {}) {
    if (!Array.isArray(rects) || !rects.length) return [];
    const sorted = rects
      .filter(r => r && Number.isFinite(r.left) && Number.isFinite(r.top) && r.right > r.left && r.bottom > r.top)
      .sort((a, b) => (a.baseline - b.baseline) || (a.left - b.left));
    if (!sorted.length) return [];

    // 1. Group rects into visual lines by baseline proximity
    const lines = [];
    for (const r of sorted) {
      let bestLine = null;
      let bestDist = Infinity;
      for (let i = lines.length - 1; i >= Math.max(0, lines.length - 6); i--) {
        const ln = lines[i];
        const tol = Math.max(4.5, ln.fontHeight * 0.55, r.fontHeight * 0.55);
        const dist = Math.abs(ln.baseline - r.baseline);
        if (dist <= tol && dist < bestDist) {
          bestDist = dist;
          bestLine = ln;
        }
      }
      if (bestLine) {
        bestLine.rects.push(r);
        if (r.right - r.left >= 10) {
          bestLine.baselines.push(r.baseline);
          bestLine.baselines.sort((x, y) => x - y);
          bestLine.baseline = bestLine.baselines[Math.floor(bestLine.baselines.length / 2)];
          bestLine.fontHeights.push(r.fontHeight);
          bestLine.fontHeights.sort((x, y) => x - y);
          bestLine.fontHeight = bestLine.fontHeights[Math.floor(bestLine.fontHeights.length / 2)];
        }
      } else {
        lines.push({
          baseline: r.baseline,
          baselines: [r.baseline],
          fontHeight: r.fontHeight,
          fontHeights: [r.fontHeight],
          rects: [r],
        });
      }
    }

    // 2. Within each line, merge adjacent rects into smooth horizontal ribbons (never bridging 2-column gutters!)
    const maxW = viewport ? viewport.width : 4000;
    const maxH = viewport ? viewport.height : 4000;
    const padX = Math.max(2, 2.2 * pdfScale);
    const padY = Math.max(0.5, 0.75 * pdfScale);
    const ribbons = [];

    for (const ln of lines) {
      ln.rects.sort((a, b) => a.left - b.left);
      const horizLimit = maxHorizontalGap != null
        ? maxHorizontalGap
        : Math.max(22 * pdfScale, ln.fontHeight * 2.4);

      const segGroups = [[ln.rects[0]]];
      for (let i = 1; i < ln.rects.length; i++) {
        const cur = ln.rects[i];
        const grp = segGroups[segGroups.length - 1];
        const grpMaxRight = grp.reduce((m, x) => Math.max(m, x.right), -Infinity);
        if (cur.left - grpMaxRight <= horizLimit) {
          grp.push(cur);
        } else {
          segGroups.push([cur]);
        }
      }

      for (const grp of segGroups) {
        let minLeft = Infinity;
        let maxRight = -Infinity;
        // Compute dominant body-sized vertical bounds so tiny sub/superscripts never skew the whole line height
        const normalRects = grp.filter(x => x.fontHeight >= ln.fontHeight * 0.72);
        const refRects = normalRects.length ? normalRects : grp;
        const tops = refRects.map(x => x.top).sort((a, b) => a - b);
        const bottoms = refRects.map(x => x.bottom).sort((a, b) => a - b);
        let ribTop = tops[Math.floor(tops.length * 0.25)];
        let ribBottom = bottoms[Math.floor(bottoms.length * 0.75)];

        for (const r of grp) {
          if (r.left < minLeft) minLeft = r.left;
          if (r.right > maxRight) maxRight = r.right;
          // Gently cover taller glyphs without letting anomalous outliers explode the box
          if (r.top < ribTop && (ribTop - r.top) <= ln.fontHeight * 0.45) ribTop = r.top;
          if (r.bottom > ribBottom && (r.bottom - ribBottom) <= ln.fontHeight * 0.35) ribBottom = r.bottom;
        }

        const left = Math.max(0, minLeft - padX);
        const top = Math.max(0, ribTop - padY);
        const right = Math.min(maxW, maxRight + padX);
        const bottom = Math.min(maxH, ribBottom + padY);
        if (right > left + 1 && bottom > top + 1) {
          ribbons.push({ left, top, width: right - left, height: bottom - top });
        }
      }
    }

    ribbons.sort((a, b) => (a.top - b.top) || (a.left - b.left));

    // 3. De-overlap vertically adjacent ribbons so tight single-spaced lines NEVER create dark multiplied seams
    const minInterLineGap = Math.max(0.5, 0.6 * pdfScale);
    for (let i = 0; i < ribbons.length; i++) {
      const a = ribbons[i];
      const aBottom = a.top + a.height;
      const aRight = a.left + a.width;
      for (let j = i + 1; j < ribbons.length; j++) {
        const b = ribbons[j];
        if (b.top >= aBottom + minInterLineGap) break;
        const bRight = b.left + b.width;
        const horizOverlap = a.left < bRight && b.left < aRight;
        if (horizOverlap && aBottom > b.top - minInterLineGap) {
          const mid = (aBottom + b.top) / 2;
          const newABottom = Math.max(a.top + 2, mid - minInterLineGap / 2);
          const newBTop = Math.min(b.top + b.height - 2, mid + minInterLineGap / 2);
          a.height = Math.max(2, newABottom - a.top);
          const oldBBottom = b.top + b.height;
          b.top = newBTop;
          b.height = Math.max(2, oldBBottom - newBTop);
        }
      }
    }
    return ribbons;
  }

  function applyYellowHighlightOnTextLayer(textLayerDiv, highlightText, options = {}) {
    const miss = (location = "page_only") => ({
      matchedCount: 0, firstMatchedSpan: null, firstHighlightEl: null, ribbons: [], location,
    });
    if (!highlightText || !textLayerDiv) return miss();
    const needle = normalizePdfPassage(String(highlightText).trim().replace(/^[“"']+|[”"']+$/g, "")).trim();
    if (!needle || needle.includes("\0") || needle.includes("\u0001")) return miss();
    const { viewport, highlightLayer, pageNo = typeof currentPdfPage === "number" ? currentPdfPage : null } = options;
    const scale = viewport?.scale || options.scale || 1;
    const rawItems = buildPdfHighlightItems(textLayerDiv, { ...options, scale });
    if (!rawItems.length) return miss();
    const pipeQuery = pdfTableQuery(needle);
    const boxedTableProse = pipeQuery ? null : stripSyntheticMdTable(needle);
    const query = pipeQuery || boxedTableProse || needle;
    // Wide spaces are allowed only for complete numeric table rows. A number
    // alone, or a prose passage with a number in another column, cannot opt in.
    const table = Boolean(pipeQuery) || (query.match(/(?:^|\s)[+−-]?\d+[.,]\d+/gu) || []).length >= 4;

    const hints = Array.isArray(options.regions) ? options.regions : [];
    const regions = hints
      .filter(reg => reg && (reg.page == null || Number(reg.page) === pageNo))
      .map(reg => computeOverlayRectFromDescriptor(reg, viewport, scale))
      .filter(Boolean);
    if (hints.length !== regions.length) return miss("outside_region");
    const insideRegion = rect => regions.some(r => {
      const x = (rect.left + rect.right) / 2;
      const y = (rect.top + rect.bottom) / 2;
      return x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height;
    });

    const isCleanBoundary = (text, start, end, qStr) => {
      if (/[\p{L}\d]/u.test(text[start - 1] || "") && /^[\p{L}\d]/u.test(qStr)) return false;
      if (/[\p{L}\d]$/u.test(qStr) && /[\p{L}\d]/u.test(text[end] || "")) return false;
      if (/^\d/.test(qStr) && /(?:[+\-−]\s*|[.,])$/.test(text.slice(0, start))) return false;
      if (/\d$/.test(qStr) && /^(?:\s*%|[.,]\d)/.test(text.slice(end))) return false;
      return true;
    };

    const collectIntervalsForSpan = (itemsList, posList, text, start, end) => {
      const intervals = new Map();
      for (let j = start; j < end; j++) {
        if (!posList[j] || text[j] === " " || text[j] === "\u0001" || text[j] === "\0") continue;
        const [i, lo, hi] = posList[j];
        const prev = intervals.get(i);
        if (prev) prev.end = hi;
        else intervals.set(i, { start: lo, end: hi });
      }
      if (!intervals.size) return null;
      const rects = Array.from(intervals, ([i, range]) => computeSubItemPdfRect(itemsList[i], range.start, range.end));
      return { intervals, rects };
    };

    const runExactInOrder = (itemsList, text, posList, qStr) => {
      const hits = [];
      let sawOutside = false;
      if (!qStr) return { hits, sawOutside, ambiguous: false };
      for (let start = text.indexOf(qStr); start >= 0; start = text.indexOf(qStr, start + 1)) {
        const end = start + qStr.length;
        if (!isCleanBoundary(text, start, end, qStr)) continue;
        const collected = collectIntervalsForSpan(itemsList, posList, text, start, end);
        if (!collected) continue;
        if (regions.length && !collected.rects.every(insideRegion)) {
          sawOutside = true;
          continue;
        }
        hits.push({ ...collected, itemsList });
        if (hits.length > 1) return { hits, sawOutside, ambiguous: true };
      }
      return { hits, sawOutside, ambiguous: false };
    };

    // Stage 2 helper: Space-insensitive exact match within hard \0 barriers (fixes Vietnamese/PDF.js kerning splits like "đ ộng" vs "động")
    const runSpaceInsensitiveExact = (itemsList, text, posList, qStr) => {
      const hits = [];
      let sawOutside = false;
      const compactQ = qStr.replace(/\s+/gu, "");
      if (compactQ.length < 28 || compactQ.includes("\0")) return { hits, sawOutside, ambiguous: false };
      const compactChars = [];
      const origIdxMap = [];
      for (let j = 0; j < text.length; j++) {
        const ch = text[j];
        if (ch === " ") continue;
        compactChars.push(ch);
        origIdxMap.push(j);
      }
      const compactText = compactChars.join("");
      for (let cs = compactText.indexOf(compactQ); cs >= 0; cs = compactText.indexOf(compactQ, cs + 1)) {
        const ce = cs + compactQ.length;
        const origStart = origIdxMap[cs];
        const origEnd = origIdxMap[ce - 1] + 1;
        if (!isCleanBoundary(text, origStart, origEnd, qStr)) continue;
        const collected = collectIntervalsForSpan(itemsList, posList, text, origStart, origEnd);
        if (!collected) continue;
        if (regions.length && !collected.rects.every(insideRegion)) {
          sawOutside = true;
          continue;
        }
        hits.push({ ...collected, itemsList });
        if (hits.length > 1) return { hits, sawOutside, ambiguous: true };
      }
      return { hits, sawOutside, ambiguous: false };
    };

    // Stage 3 helper: Strict verified multi-anchor match for long quotes (>= 56 chars, >= 9 words)
    // with 1-2 dropped/truncated words, running header prefix, or trailing inline formula.
    // Enforces ZERO contradicting numbers/signs/units/negations and strict single-cluster uniqueness.
    const extractNumericSignatures = (s) => (s.match(/[+−-]?\d+(?:[.,]\d+)*%?/gu) || []);
    const extractNegations = (s) => (s.toLowerCase().match(/(?:^|[^\p{L}\d])(?:not|never|no|none|neither|without|không|chưa)(?=[^\p{L}\d]|$)/gu) || []).map(w => w.replace(/^[^\p{L}\d]+/u, ""));

    const runVerifiedAnchorCluster = (itemsList, text, posList, qStr) => {
      const qWords = qStr.split(/\s+/).filter(Boolean);
      if (qStr.length < 56 || qWords.length < 9) return { hit: null, sawOutside: false, ambiguous: false };
      const pageH = viewport?.height || 800;
      const isLongMultiPara = qWords.length >= 55;
      const maxWinH = pageH * (table ? 0.68 : (isLongMultiPara ? 0.74 : 0.36));
      const maxAnchorGap = isLongMultiPara ? 480 : 260;
      const anchorMatches = [];
      const seenSpanKeys = new Set();

      // Slide longest verbatim non-overlapping anchors (>= 5 words & >= 26 chars, or >= 3 numeric table tokens)
      let wi = 0;
      while (wi < qWords.length) {
        let bestMatch = null;
        const maxLen = Math.min(qWords.length - wi, 14);
        for (let len = maxLen; len >= 4; len--) {
          const sliceWords = qWords.slice(wi, wi + len);
          const phrase = sliceWords.join(" ");
          const numCount = (phrase.match(/\d+[.,]\d+/gu) || []).length;
          const okLen = (len >= 5 && phrase.length >= 26) || (table && numCount >= 3 && phrase.length >= 16);
          if (!okLen) continue;
          const posHits = [];
          for (let start = text.indexOf(phrase); start >= 0; start = text.indexOf(phrase, start + 1)) {
            const end = start + phrase.length;
            if (!isCleanBoundary(text, start, end, phrase)) continue;
            posHits.push({ start, end, phrase, wordStart: wi, wordEnd: wi + len, wordCount: len });
            if (posHits.length > 4) break;
          }
          if (posHits.length >= 1 && posHits.length <= 3) {
            bestMatch = posHits;
            break;
          }
        }
        if (bestMatch) {
          for (const h of bestMatch) {
            const sk = `${h.start}:${h.end}`;
            if (!seenSpanKeys.has(sk)) {
              seenSpanKeys.add(sk);
              anchorMatches.push(h);
            }
          }
          wi = bestMatch[0].wordEnd;
        } else {
          wi += 1;
        }
      }

      if (!anchorMatches.length) return { hit: null, sawOutside: false, ambiguous: false };
      anchorMatches.sort((a, b) => a.start - b.start);

      // Build spatially compact clusters (no \0 hard barrier between consecutive anchors in same cluster unless table/multi-para math)
      const clusters = [];
      for (const m of anchorMatches) {
        let placed = false;
        for (const cl of clusters) {
          const prev = cl.anchors[cl.anchors.length - 1];
          const gapText = text.slice(prev.end, m.start);
          if (!table && !isLongMultiPara && gapText.includes("\0")) continue;
          if (m.start >= prev.start && m.start - prev.end <= maxAnchorGap && m.wordStart >= prev.wordStart) {
            cl.anchors.push(m);
            placed = true;
            break;
          }
        }
        if (!placed) clusters.push({ anchors: [m] });
      }

      let sawOutside = false;
      const validClusters = [];
      for (const cl of clusters) {
        let anchorsToUse = cl.anchors;
        if (regions.length) {
          const inReg = [];
          for (const a of cl.anchors) {
            const col = collectIntervalsForSpan(itemsList, posList, text, a.start, a.end);
            if (col && col.rects.every(insideRegion)) inReg.push(a);
            else sawOutside = true;
          }
          if (!inReg.length) continue;
          // For standard-length quotes, ALL anchors must sit inside regions; for multi-paragraph chunks whose
          // region only bounds the opening paragraph, keep only the verified anchors strictly inside regions.
          if (!isLongMultiPara && inReg.length !== cl.anchors.length) continue;
          anchorsToUse = inReg;
        }

        const coveredWordIdx = new Set();
        const mergedIntervals = new Map();
        let minStart = Infinity;
        let maxEnd = -Infinity;
        let totalChars = 0;
        let minWordStart = Infinity;
        let maxWordEnd = -Infinity;
        for (const a of anchorsToUse) {
          if (a.start < minStart) minStart = a.start;
          if (a.end > maxEnd) maxEnd = a.end;
          if (a.wordStart < minWordStart) minWordStart = a.wordStart;
          if (a.wordEnd > maxWordEnd) maxWordEnd = a.wordEnd;
          totalChars += a.phrase.length;
          for (let k = a.wordStart; k < a.wordEnd; k++) coveredWordIdx.add(k);
          for (let j = a.start; j < a.end; j++) {
            if (!posList[j] || text[j] === " " || text[j] === "\u0001" || text[j] === "\0") continue;
            const [i, lo, hi] = posList[j];
            const prev = mergedIntervals.get(i);
            if (prev) {
              prev.start = Math.min(prev.start, lo);
              prev.end = Math.max(prev.end, hi);
            } else {
              mergedIntervals.set(i, { start: lo, end: hi });
            }
          }
        }
        const coverage = coveredWordIdx.size / qWords.length;
        const matchedSpanNums = extractNumericSignatures(text.slice(minStart, maxEnd));
        const okCoverage = (coverage >= 0.50 && coveredWordIdx.size >= 7 && totalChars >= 42) ||
          (table && matchedSpanNums.length >= 5 && coverage >= 0.35) ||
          (isLongMultiPara && coveredWordIdx.size >= 18 && totalChars >= 110);
        if (!okCoverage || !mergedIntervals.size) continue;

        // Zero-contradiction numeric/unit & negation polarity audit against matched query range
        const matchedQueryBody = qWords.slice(minWordStart, maxWordEnd).join(" ");
        const qNums = extractNumericSignatures(matchedQueryBody);
        const pageSpanText = text.slice(minStart, maxEnd);
        const pNums = new Set(extractNumericSignatures(pageSpanText));
        if (qNums.some(n => !pNums.has(n))) continue;
        const qNegs = extractNegations(matchedQueryBody);
        const pNegs = extractNegations(pageSpanText);
        if (qNegs.length !== pNegs.length && (qNegs.length === 0 || pNegs.length === 0)) continue;

        const rects = Array.from(mergedIntervals, ([i, range]) => computeSubItemPdfRect(itemsList[i], range.start, range.end));
        const top = Math.min(...rects.map(r => r.top));
        const bottom = Math.max(...rects.map(r => r.bottom));
        if ((bottom - top) > maxWinH) continue;
        if (regions.length && !rects.every(insideRegion)) {
          sawOutside = true;
          continue;
        }
        validClusters.push({ intervals: mergedIntervals, rects, itemsList, coverage, wordCount: coveredWordIdx.size });
      }

      if (validClusters.length > 1) return { hit: null, sawOutside, ambiguous: true };
      if (validClusters.length === 1) return { hit: validClusters[0], sawOutside, ambiguous: false };
      return { hit: null, sawOutside, ambiguous: false };
    };

    const items = sortAndTagColumnsForPdfItems(rawItems, viewport?.width || 800, scale);
    const tokPrimary = tokenizePdfItems(items, { table, preserveHyphen: query.includes("-") });
    const strictText = tokPrimary.pageText.replace(/\u0001/gu, "\0");
    const sameColText = tokPrimary.pageText.replace(/\u0001/gu, " ");
    const bulletStripped = query.replace(/^[•●▪◦‣∙\uF0B7\-–—*]\s+/u, "").trim();

    let outside = false;
    let matched = null;

    const tryPass = (res) => {
      if (res.sawOutside) outside = true;
      if (res.ambiguous) return "ambiguous";
      if (res.hits && res.hits.length === 1) {
        matched = res.hits[0];
        return "hit";
      }
      if (res.hit) {
        matched = res.hit;
        return "hit";
      }
      return "miss";
    };

    // Stage 1a: Strict exact match (zero barrier crossing)
    let state1 = tryPass(runExactInOrder(items, strictText, tokPrimary.positions, query));
    if (state1 === "ambiguous") return miss("ambiguous");

    // Stage 1b: Bullet-stripped exact match (PDFs often render bullets as vector circles or Wingdings glyphs)
    if (!matched && bulletStripped && bulletStripped !== query && bulletStripped.length >= 16) {
      state1 = tryPass(runExactInOrder(items, strictText, tokPrimary.positions, bulletStripped));
      if (state1 === "ambiguous") return miss("ambiguous");
    }

    // Stage 1c: Same-column vertical paragraph/header break relaxation (ONLY for quotes >= 36 chars; horizontal \0 remains HARD)
    if (!matched && query.length >= 36 && tokPrimary.pageText.includes("\u0001")) {
      state1 = tryPass(runExactInOrder(items, sameColText, tokPrimary.positions, query));
      if (state1 === "ambiguous") return miss("ambiguous");
      if (!matched && bulletStripped && bulletStripped !== query && bulletStripped.length >= 36) {
        state1 = tryPass(runExactInOrder(items, sameColText, tokPrimary.positions, bulletStripped));
        if (state1 === "ambiguous") return miss("ambiguous");
      }
    }

    // Stage 1d: Horizontal row-order table pass for numeric table queries on mixed-layout pages
    let rowItems = null;
    let tokRow = null;
    if (!matched && table) {
      rowItems = sortAndTagColumnsForPdfItems(rawItems, viewport?.width || 800, scale, { forceSingleColumn: true });
      tokRow = tokenizePdfItems(rowItems, { table: true, preserveHyphen: query.includes("-") });
      const rowText = tokRow.pageText.replace(/\u0001/gu, " ");
      state1 = tryPass(runExactInOrder(rowItems, rowText, tokRow.positions, query));
      if (state1 === "ambiguous") return miss("ambiguous");
    }

    // Stage 2: Space-insensitive exact match within \0 segments (fixes PDF.js kerning splits like "đ ộng" vs "động")
    if (!matched && query.length >= 32) {
      const qForCompact = bulletStripped && bulletStripped.length >= 32 ? bulletStripped : query;
      const textForCompact = qForCompact.length >= 36 ? sameColText : strictText;
      state1 = tryPass(runSpaceInsensitiveExact(items, textForCompact, tokPrimary.positions, qForCompact));
      if (state1 === "ambiguous") return miss("ambiguous");
      if (!matched && table && rowItems && tokRow) {
        state1 = tryPass(runSpaceInsensitiveExact(rowItems, tokRow.pageText.replace(/\u0001/gu, " "), tokRow.positions, qForCompact));
        if (state1 === "ambiguous") return miss("ambiguous");
      }
    }

    // Stage 3: Strict verified multi-anchor match for long quotes with dropped words / truncated tail / running header
    if (!matched) {
      const qForAnchor = bulletStripped || query;
      state1 = tryPass(runVerifiedAnchorCluster(items, sameColText, tokPrimary.positions, qForAnchor));
      if (state1 === "ambiguous") return miss("ambiguous");
      if (!matched && table && rowItems && tokRow) {
        state1 = tryPass(runVerifiedAnchorCluster(rowItems, tokRow.pageText.replace(/\u0001/gu, " "), tokRow.positions, qForAnchor));
        if (state1 === "ambiguous") return miss("ambiguous");
      }
    }

    if (!matched) {
      // A readable but contradictory passage must never be hidden by a fallback
      // to its box, even when the backend tagged that box as OCR or a table.
      const readable = items.some(it => regions.some(r =>
        it.right > r.left && it.left < r.left + r.width &&
        it.bottom > r.top && it.top < r.top + r.height));
      if (outside || readable) return miss("outside_region");
      return miss();
    }

    const { intervals, rects, itemsList } = matched;
    const spans = Array.from(intervals.keys(), i => itemsList[i].span).filter(Boolean);
    const ribbons = mergeLineHighlightRects(rects, viewport, scale,
      { maxHorizontalGap: table ? 48 * scale : null });
    const result = {
      matchedCount: ribbons.length, firstMatchedSpan: spans[0] || null,
      firstHighlightEl: null, ribbons, location: "exact",
    };
    if (options.measureOnly) return result;
    if (highlightLayer && viewport) {
      for (const rect of ribbons) {
        const el = document.createElement("div");
        el.className = "pdf-text-highlight-ribbon";
        for (const key of ["left", "top", "width", "height"]) el.style[key] = rect[key] + "px";
        highlightLayer.appendChild(el);
        if (!result.firstHighlightEl) result.firstHighlightEl = el;
      }
    } else {
      for (const span of spans) span.classList.add("pdf-highlight-match");
      result.matchedCount = spans.length;
      result.firstHighlightEl = result.firstMatchedSpan;
    }
    return result;
  }

  // Bind PDF.js Toolbar Controls
  const prevBtn = document.getElementById("pdfPrevPageBtn");
  if (prevBtn) {
    prevBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfPage > 1) {
        scrollToPdfPage(currentPdfPage - 1, { smooth: true });
      }
    });
  }
  const nextBtn = document.getElementById("pdfNextPageBtn");
  if (nextBtn) {
    nextBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfPage < currentPdfDoc.numPages) {
        scrollToPdfPage(currentPdfPage + 1, { smooth: true });
      }
    });
  }
  const fitWidthBtn = document.getElementById("pdfFitWidthBtn");
  if (fitWidthBtn) {
    fitWidthBtn.addEventListener("click", () => {
      pdfAutoFitMode = true;
      syncPdfFitWidthButton();
      if (currentPdfDoc && currentPdfUrl) {
        const targetP = highlightedPdfPage || currentPdfPage;
        renderPdfWithHighlight(currentPdfUrl, targetP, currentHighlightPhrase, {
          regions: currentHighlightRegions,
          figureBox: currentFigureBox,
          forceRebuild: true,
        });
      }
    });
  }
  const zoomInBtn = document.getElementById("pdfZoomInBtn");
  if (zoomInBtn) {
    zoomInBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfScale < 2.5) {
        pdfAutoFitMode = false;
        syncPdfFitWidthButton();
        currentPdfScale = Math.min(2.5, Math.round((currentPdfScale + 0.15) * 100) / 100);
        const targetP = highlightedPdfPage || currentPdfPage;
        renderPdfWithHighlight(currentPdfUrl, targetP, currentHighlightPhrase, {
          regions: currentHighlightRegions,
          figureBox: currentFigureBox,
          forceRebuild: true,
        });
      }
    });
  }
  const zoomOutBtn = document.getElementById("pdfZoomOutBtn");
  if (zoomOutBtn) {
    zoomOutBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfScale > 0.55) {
        pdfAutoFitMode = false;
        syncPdfFitWidthButton();
        currentPdfScale = Math.max(0.55, Math.round((currentPdfScale - 0.15) * 100) / 100);
        const targetP = highlightedPdfPage || currentPdfPage;
        renderPdfWithHighlight(currentPdfUrl, targetP, currentHighlightPhrase, {
          regions: currentHighlightRegions,
          figureBox: currentFigureBox,
          forceRebuild: true,
        });
      }
    });
  }

  // ==================== JUMP TO EXACT PDF PAGE ====================
  async function jumpToPdfPage(pageNo = 1, docId = null, highlightText = null, { exactDocument = false, regions = [], figureBox = null, sha256 = "" } = {}) {
    const p = Number(pageNo);
    if (!Number.isSafeInteger(p) || p < 1) return;
    const resolve = () => exactDocument
      ? state.documents.find(doc => doc.id === docId)
      : (docId ? resolveMotionDocumentStrict(docId, {allowUniqueNameFallback:true}) : resolveTargetDocument(null));
    let targetDoc = resolve();
    if (!targetDoc) {
      await loadDocuments();
      targetDoc = resolve();
    }
    if (!targetDoc) return;
    const knownSha = targetDoc.document_sha256 || targetDoc.sha256;
    if (sha256 && knownSha && sha256 !== knownSha) {
      window.showResearchDeskToast?.("Phiên bản tài liệu đã thay đổi.", "warning");
      return;
    }

    pendingSidecarPdfTarget = null;
    if (activeLiveSidecarSync) {
      activeLiveSidecarSync.notifyUserDocSwitch(targetDoc.id);
    }
    state.selectedDocId = targetDoc.id;
    openSidecar();
    switchSidecarTab("pdfViewerTab");

    // Update sidecar title and pop-out URL
    const sidecarDocTitle = document.getElementById("sidecarDocTitle");
    if (sidecarDocTitle) {
      const displayTitle = targetDoc.title || targetDoc.name || "Tài liệu học thuật";
      sidecarDocTitle.textContent = `${displayTitle} • Trang ${p}`;
      sidecarDocTitle.title = `${displayTitle} (Đang xem trang ${p})`;
    }

    const docFileUrl = documentFileUrl(targetDoc.id, sha256 || knownSha);
    const openExtBtn = document.getElementById("openExternalPdfBtn");
    if (openExtBtn) {
      const externalUrl = exactDocument ? docFileUrl : (targetDoc.source_url || docFileUrl);
      openExtBtn.href = `${externalUrl}#page=${p}`;
      openExtBtn.title = `Mở tài liệu tại Trang ${p} trong tab mới`;
      openExtBtn.style.display = "inline-flex";
    }

    const downloadBtn = document.getElementById("downloadDocBtn");
    if (downloadBtn) {
      downloadBtn.href = docFileUrl;
      downloadBtn.download = targetDoc.name || "academic_paper.pdf";
      downloadBtn.style.display = "inline-flex";
    }

    const mdViewer = document.getElementById("docMdViewer");
    if (mdViewer) mdViewer.style.display = "none";

    // Attempt interactive PDF.js rendering with Warm Yellow Highlight & Figure Bounding Frame
    const renderedPdfjs = await renderPdfWithHighlight(docFileUrl, p, highlightText, { regions, figureBox });
    if (renderedPdfjs) {
      const pdfWrapper = document.getElementById("pdfFrameWrapper");
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (pdfFrame && pdfFrame.src !== "about:blank") pdfFrame.src = "about:blank";
      return;
    }

    // Fallback to Native Chromium iframe ONLY if PDF.js is unavailable
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pdfjsToolbar = document.getElementById("pdfjsToolbar");
    if (pdfjsContainer) pdfjsContainer.style.display = "none";
    if (pdfjsToolbar) pdfjsToolbar.style.display = "none";

    const pdfWrapper = document.getElementById("pdfFrameWrapper");
    if (pdfWrapper) pdfWrapper.style.display = "block";
    const targetUrl = `${docFileUrl}#page=${p}&zoom=page-fit`;

    try {
      const currentSrc = pdfFrame.src || "";
      if (currentSrc.includes(`/api/documents/${encodeURIComponent(targetDoc.id)}/file`)) {
        pdfFrame.src = "about:blank";
        setTimeout(() => {
          pdfFrame.src = targetUrl;
        }, 40);
      } else {
        pdfFrame.src = targetUrl;
      }
    } catch (e) {
      pdfFrame.src = targetUrl;
    }
  }

  async function viewDocumentInSidecar(docId, options = {}) {
    const preserveTab = Boolean(options && options.preserveTab);
    const openIfCollapsed = options?.openIfCollapsed !== false;
    const isLiveSync = Boolean(options && options.isLiveSync);
    const cancelSignal = options?.cancelSignal || null;
    const requestedPage = Math.max(1, parseInt(options?.pageNo, 10) || 1);

    if (isCancelSignalAborted(cancelSignal)) {
      return {
        ok: false,
        cancelled: true,
        preempted: true,
        docId: currentPdfDocId,
        pageNo: currentPdfPage,
        renderJobId: pdfRenderJobCounter,
      };
    }

    let doc = resolveTargetDocument(docId);
    if (!doc) {
      doc = { id: docId, name: docId };
    }
    if (!isLiveSync && activeLiveSidecarSync) {
      activeLiveSidecarSync.notifyUserDocSwitch(doc.id);
    }

    const docFileUrl = catalogPdfUrl(doc.id);
    const docNameLow = (doc.name || "").toLowerCase();
    const docPathLow = (doc.path || "").toLowerCase();
    const hasPdf = Boolean(doc.has_pdf || doc.doc_type === "pdf" || docNameLow.endsWith(".pdf") || docPathLow.endsWith(".pdf"));

    let sidecarHeaderApplied = false;
    const applySidecarDocHeader = (resolvedPageNo = requestedPage) => {
      sidecarHeaderApplied = true;
      const effectivePage = Math.max(1, parseInt(resolvedPageNo, 10) || requestedPage || 1);
      state.selectedDocId = doc.id;
      const sidecarDocTitle = document.getElementById("sidecarDocTitle");
      if (sidecarDocTitle) {
        const displayTitle = doc.title || doc.name || "Tài liệu học thuật";
        const pageLabel = effectivePage > 1 ? ` • Trang ${effectivePage}` : "";
        sidecarDocTitle.textContent = `${displayTitle}${pageLabel}`;
        sidecarDocTitle.title = `${displayTitle}${pageLabel}`;
      }
      // Download button: ONLY show if real PDF exists
      const downloadBtn = document.getElementById("downloadDocBtn");
      if (downloadBtn) {
        if (hasPdf) {
          downloadBtn.href = docFileUrl;
          downloadBtn.download = doc.name || "academic_paper.pdf";
          downloadBtn.style.display = "inline-flex";
        } else {
          downloadBtn.style.display = "none";
        }
      }
      // Open in new tab button
      const openExtBtn = document.getElementById("openExternalPdfBtn");
      if (openExtBtn) {
        const extTarget = doc.source_url || `${docFileUrl}#page=${effectivePage}`;
        openExtBtn.href = extTarget;
        openExtBtn.title = doc.source_url ? "Mở bài báo gốc tại trang xuất bản" : "Mở tệp trong tab mới";
        openExtBtn.style.display = "inline-flex";
      }
      // Update Tab 1 Label
      const tabPdfLabel = document.getElementById("tabPdfLabel");
      if (tabPdfLabel) {
        tabPdfLabel.textContent = hasPdf ? "Bài Báo PDF Gốc" : "Hồ Sơ & Tham Chiếu Gốc";
      }
    };

    // For manual clicks or non-PDF items, update header immediately; for live PDF sync,
    // defer header/selection updates until the synchronous swap after target page render completes.
    if (!isLiveSync || !hasPdf) {
      applySidecarDocHeader(requestedPage);
    }

    const pdfWrapper = document.getElementById("pdfFrameWrapper");
    const mdViewer = document.getElementById("docMdViewer");
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pdfjsToolbar = document.getElementById("pdfjsToolbar");

    const isSidecarCollapsed = Boolean(sidecar && sidecar.classList.contains("collapsed"));
    if (openIfCollapsed) {
      openSidecar();
    }
    if (!preserveTab) {
      switchSidecarTab("pdfViewerTab");
    }

    const pdfTabEl = document.getElementById("pdfViewerTab");
    const isPdfTabVisible = (!isSidecarCollapsed || openIfCollapsed) && (!preserveTab || Boolean(pdfTabEl && pdfTabEl.classList.contains("active")));

    // If PDF tab isn't currently visible (e.g., Sidecar collapsed or viewing Evidence tab during session switch),
    // clear stale old-chat canvas, pre-warm PDF.js cache in background, and defer canvas draw until PDF tab opens.
    if (hasPdf && !isPdfTabVisible) {
      if (isCancelSignalAborted(cancelSignal)) {
        return { ok: false, cancelled: true, preempted: true, docId: currentPdfDocId, pageNo: currentPdfPage, renderJobId: pdfRenderJobCounter };
      }
      if (currentPdfUrl && currentPdfUrl !== docFileUrl) {
        clearStalePdfCanvas();
      }
      pendingSidecarPdfTarget = { docId: doc.id, pageNo: requestedPage };
      preloadPdfDocument(docFileUrl);
      return { ok: false, deferred: true, docId: doc.id, pageNo: requestedPage };
    }

    pendingSidecarPdfTarget = null;

    // Skip redundant rebuild if the exact same full multi-page PDF is already mounted with no active highlight
    if (
      hasPdf &&
      renderedPdfUrl === docFileUrl &&
      currentPdfDoc &&
      pdfPageSlots.size === currentPdfDoc.numPages &&
      currentPdfPage === requestedPage &&
      !currentHighlightPhrase &&
      !currentFigureBox &&
      (!currentHighlightRegions || !currentHighlightRegions.length)
    ) {
      if (isCancelSignalAborted(cancelSignal)) {
        return { ok: false, cancelled: true, preempted: true, docId: currentPdfDocId, pageNo: currentPdfPage, renderJobId: pdfRenderJobCounter };
      }
      if (mdViewer) mdViewer.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (pdfjsContainer) pdfjsContainer.style.display = "block";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "flex";
      const readySlot = pdfPageSlots.get(requestedPage);
      if (readySlot && !readySlot.rendered) {
        await ensurePdfPageRendered(requestedPage, pdfRenderJobCounter, cancelSignal);
        if (isCancelSignalAborted(cancelSignal)) {
          return { ok: false, cancelled: true, preempted: true, docId: currentPdfDocId, pageNo: currentPdfPage, renderJobId: pdfRenderJobCounter };
        }
      }
      const verifiedSame = Boolean(
        currentPdfUrl === docFileUrl &&
        currentPdfDocId === doc.id &&
        pdfPageSlots.get(requestedPage)?.rendered
      );
      if (verifiedSame && isLiveSync && !sidecarHeaderApplied) {
        applySidecarDocHeader(currentPdfPage);
      }
      return { ok: verifiedSame, docId: currentPdfDocId, pageNo: currentPdfPage, renderJobId: pdfRenderJobCounter };
    }

    if (hasPdf) {
      if (!isLiveSync && mdViewer) mdViewer.style.display = "none";
      const renderedPdfjs = await renderPdfWithHighlight(docFileUrl, requestedPage, null, {
        regions: [],
        figureBox: null,
        isLiveSync,
        cancelSignal,
        onSwapCommit: isLiveSync ? applySidecarDocHeader : null,
      });
      if (renderedPdfjs === "cancelled" || isCancelSignalAborted(cancelSignal)) {
        return {
          ok: false,
          cancelled: true,
          preempted: true,
          docId: currentPdfDocId,
          pageNo: currentPdfPage,
          renderJobId: pdfRenderJobCounter,
        };
      }
      if (renderedPdfjs) {
        if (pdfWrapper) pdfWrapper.style.display = "none";
        if (pdfFrame && pdfFrame.src !== "about:blank") pdfFrame.src = "about:blank";
        const clampedPage = currentPdfDoc ? Math.min(Math.max(1, requestedPage), currentPdfDoc.numPages) : requestedPage;
        const verifiedMounted = Boolean(
          currentPdfUrl === docFileUrl &&
          currentPdfDocId === doc.id &&
          currentPdfDoc &&
          pdfPageSlots.get(clampedPage)?.rendered
        );
        if (verifiedMounted && isLiveSync && !sidecarHeaderApplied) {
          applySidecarDocHeader(clampedPage);
        }
        return {
          ok: verifiedMounted,
          preempted: !verifiedMounted && currentPdfUrl !== docFileUrl,
          docId: currentPdfDocId,
          pageNo: currentPdfPage,
          renderJobId: pdfRenderJobCounter,
        };
      }

      if (isCancelSignalAborted(cancelSignal)) {
        return {
          ok: false,
          cancelled: true,
          preempted: true,
          docId: currentPdfDocId,
          pageNo: currentPdfPage,
          renderJobId: pdfRenderJobCounter,
        };
      }

      if (isLiveSync && typeof window.pdfjsLib !== "undefined") {
        return {
          ok: false,
          error: true,
          docId: currentPdfDocId,
          pageNo: currentPdfPage,
          renderJobId: pdfRenderJobCounter,
        };
      }

      // Fallback to native Chromium iframe ONLY if PDF.js is unavailable (and not cancelled)
      if (isLiveSync) applySidecarDocHeader();
      if (pdfjsContainer) pdfjsContainer.style.display = "none";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "block";
      if (pdfFrame) {
        pdfFrame.src = `${docFileUrl}#page=${requestedPage}`;
      }
      return { ok: false, fallbackIframe: true, docId: doc.id, pageNo: requestedPage };
    } else {
      if (pdfjsContainer) pdfjsContainer.style.display = "none";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (pdfFrame && pdfFrame.src !== "about:blank") pdfFrame.src = "about:blank";
      if (mdViewer) {
        mdViewer.style.display = "block";
        const titleStr = doc.title || doc.name || "Tài liệu học thuật";
        const authorsStr = (doc.authors && doc.authors.length) ? (Array.isArray(doc.authors) ? doc.authors.join(", ") : doc.authors) : "Nhóm nghiên cứu";
        const sourceStr = doc.source || "Kho Lưu Trữ Học Thuật Quốc Tế";
        const sourceUrl = doc.source_url || "";
        const yearStr = doc.year || 2024;
        const abstractStr = doc.abstract || "";

        mdViewer.innerHTML = `
          <div class="academic-ref-profile" style="padding: 24px 28px; max-width: 800px; margin: 0 auto; color: #18181b;">
            <div style="display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; background: #f4f4f5; border: 1px solid #e4e4e7; border-radius: 4px; font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #52525b; margin-bottom: 14px;">
              <span>Tham chiếu bài báo gốc</span>
              <span>•</span>
              <span>Xuất bản ${escapeHtml(String(yearStr))}</span>
            </div>
            
            <h2 style="font-size: 20px; font-weight: 700; line-height: 1.4; margin: 0 0 12px 0; color: #09090b;">
              ${escapeHtml(titleStr)}
            </h2>
            
            <div style="font-size: 13.5px; color: #52525b; margin-bottom: 8px;">
              <b>Tác giả:</b> ${escapeHtml(authorsStr)}
            </div>
            <div style="font-size: 13.5px; color: #52525b; margin-bottom: 18px;">
              <b>Nguồn xuất bản:</b> ${escapeHtml(sourceStr)}
            </div>

            ${sourceUrl ? `
              <div style="margin: 18px 0 24px 0; padding: 16px; background: #fafafa; border: 1px solid #e4e4e7; border-radius: 8px;">
                <div style="font-size: 12.5px; color: #71717a; margin-bottom: 10px;">
                  Tài liệu này được công bố chính thức trên trang của nhà xuất bản / cơ sở dữ liệu học thuật. Nhấn nút bên dưới để truy cập trực tiếp bài báo gốc:
                </div>
                <a href="${escapeHtml(sourceUrl)}" target="_blank" rel="noopener noreferrer" style="display: inline-flex; align-items: center; gap: 8px; padding: 10px 20px; background: #18181b; color: #ffffff; text-decoration: none; border-radius: 6px; font-size: 13.5px; font-weight: 600; transition: background 0.15s ease;">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>
                    <polyline points="15 3 21 3 21 9"/>
                    <line x1="10" y1="14" x2="21" y2="3"/>
                  </svg>
                  <span>Truy Cập Bài Báo Gốc Tại Nhà Xuất Bản ↗</span>
                </a>
              </div>
            ` : ""}

            <div style="margin-top: 20px; padding-top: 18px; border-top: 1px solid #e4e4e7;">
              <h3 style="font-size: 14.5px; font-weight: 700; margin: 0 0 10px 0; text-transform: uppercase; letter-spacing: 0.03em; color: #18181b;">
                Tóm Tắt Nội Dung Nghiên Cứu (Abstract)
              </h3>
              <p style="font-size: 14px; line-height: 1.75; color: #3f3f46; white-space: pre-wrap; margin: 0;">
                ${escapeHtml(abstractStr || "Đang cập nhật tóm tắt từ hệ thống...")}
              </p>
            </div>
          </div>
        `;
      }
    }

    openSidecar();
    switchSidecarTab("pdfViewerTab");
  }

  const sidebarResizer = document.getElementById("sidebarResizer");
  const sidecarResizer = document.getElementById("sidecarResizer");

  function syncSidecarResizerVisibility() {
    if (sidecarResizer && sidecar) {
      sidecarResizer.classList.toggle("hidden-resizer", sidecar.classList.contains("collapsed"));
    }
  }

  function initPaneResizers() {
    const rootStyle = document.documentElement.style;
    const MIN_SIDEBAR_W = 228;
    const savedSidebarW = parseInt(localStorage.getItem("researchdesk_sidebar_w") || "", 10);
    if (Number.isFinite(savedSidebarW) && savedSidebarW >= MIN_SIDEBAR_W && savedSidebarW <= 440) {
      rootStyle.setProperty("--sidebar-w", `${savedSidebarW}px`);
    } else if (Number.isFinite(savedSidebarW) && savedSidebarW < MIN_SIDEBAR_W) {
      rootStyle.setProperty("--sidebar-w", `${MIN_SIDEBAR_W}px`);
      localStorage.setItem("researchdesk_sidebar_w", String(MIN_SIDEBAR_W));
    }
    const savedSidecarW = parseInt(localStorage.getItem("researchdesk_sidecar_w") || "", 10);
    if (Number.isFinite(savedSidecarW) && savedSidecarW >= 300 && savedSidecarW <= Math.floor(window.innerWidth * 0.72)) {
      rootStyle.setProperty("--sidecar-w", `${savedSidecarW}px`);
    }
    syncSidecarResizerVisibility();

    const attachDrag = (handleEl, side) => {
      if (!handleEl) return;
      handleEl.addEventListener("dblclick", () => {
        if (side === "left") {
          localStorage.removeItem("researchdesk_sidebar_w");
          rootStyle.removeProperty("--sidebar-w");
        } else {
          localStorage.removeItem("researchdesk_sidecar_w");
          rootStyle.removeProperty("--sidecar-w");
          if (pdfAutoFitMode && currentPdfDoc && currentPdfUrl) {
            requestAnimationFrame(() => {
              renderPdfWithHighlight(currentPdfUrl, highlightedPdfPage || currentPdfPage, currentHighlightPhrase, {
                regions: currentHighlightRegions,
                figureBox: currentFigureBox,
                forceRebuild: true,
              });
            });
          }
        }
      });

      handleEl.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        handleEl.classList.add("dragging");
        document.body.classList.add("is-resizing");
        try { handleEl.setPointerCapture(e.pointerId); } catch (_) {}

        const onMove = (ev) => {
          const vw = window.innerWidth;
          const minCenter = 320;
          if (side === "left") {
            const sidecarOpen = sidecar && !sidecar.classList.contains("collapsed");
            const sidecarW = sidecarOpen ? sidecar.getBoundingClientRect().width : 0;
            const maxLeft = Math.max(MIN_SIDEBAR_W, Math.min(440, vw - sidecarW - minCenter));
            const nextW = Math.round(Math.min(maxLeft, Math.max(MIN_SIDEBAR_W, ev.clientX)));
            rootStyle.setProperty("--sidebar-w", `${nextW}px`);
          } else {
            const sidebarOpen = sidebar && !sidebar.classList.contains("collapsed");
            const sidebarW = sidebarOpen ? sidebar.getBoundingClientRect().width : 0;
            const maxRight = Math.max(300, Math.min(Math.floor(vw * 0.72), vw - sidebarW - minCenter));
            const nextW = Math.round(Math.min(maxRight, Math.max(300, vw - ev.clientX)));
            rootStyle.setProperty("--sidecar-w", `${nextW}px`);
          }
        };

        const onUp = (ev) => {
          handleEl.classList.remove("dragging");
          document.body.classList.remove("is-resizing");
          try { handleEl.releasePointerCapture(ev.pointerId); } catch (_) {}
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          window.removeEventListener("pointercancel", onUp);
          if (side === "left" && sidebar) {
            localStorage.setItem("researchdesk_sidebar_w", String(Math.round(sidebar.getBoundingClientRect().width)));
          } else if (side === "right" && sidecar) {
            localStorage.setItem("researchdesk_sidecar_w", String(Math.round(sidecar.getBoundingClientRect().width)));
            if (pdfAutoFitMode && currentPdfDoc && currentPdfUrl) {
              requestAnimationFrame(() => {
                renderPdfWithHighlight(currentPdfUrl, highlightedPdfPage || currentPdfPage, currentHighlightPhrase, {
                  regions: currentHighlightRegions,
                  figureBox: currentFigureBox,
                  forceRebuild: true,
                });
              });
            }
          }
        };

        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
        window.addEventListener("pointercancel", onUp);
      });
    };

    attachDrag(sidebarResizer, "left");
    attachDrag(sidecarResizer, "right");
  }

  const mobileDrawerBackdrop = document.getElementById("mobileDrawerBackdrop");
  const mobileSheetBackdrop = document.getElementById("mobileSheetBackdrop");
  const mobileSidebarCloseBtn = document.getElementById("mobileSidebarCloseBtn");
  const mobileTopbarBrand = document.getElementById("mobileTopbarBrand");

  function isCompactViewport() {
    return typeof window !== "undefined" && Number(window.innerWidth || 0) > 0 && window.innerWidth <= 1024;
  }

  function isPhoneViewport() {
    return typeof window !== "undefined" && Number(window.innerWidth || 0) > 0 && window.innerWidth <= 768;
  }

  function closeSidebarDrawer() {
    if (!sidebar || sidebar.classList.contains("collapsed")) return;
    sidebar.classList.add("collapsed");
    document.body.classList.add("sidebar-collapsed");
    if (toggleSidebarBtn) toggleSidebarBtn.classList.remove("active");
    const rdmSbBtn = document.getElementById("rdmToggleSidebarBtn");
    if (rdmSbBtn) rdmSbBtn.classList.remove("active");
    syncMobileDrawerBackdrop();
  }

  function closeSidecarDrawer() {
    if (!sidecar || sidecar.classList.contains("collapsed")) return;
    sidecar.classList.add("collapsed");
    if (toggleSidecarBtn) toggleSidecarBtn.classList.remove("active");
    syncSidecarResizerVisibility();
    syncMobileDrawerBackdrop();
  }

  function syncMobileDrawerBackdrop() {
    const compact = isCompactViewport();
    const sidebarOpen = Boolean(compact && sidebar && !sidebar.classList.contains("collapsed"));
    const sidecarOpen = Boolean(compact && sidecar && !sidecar.classList.contains("collapsed"));
    const popoverSheetOpen = Boolean(isPhoneViewport() && agentMatrixPopover && agentMatrixPopover.classList.contains("open"));
    if (typeof document !== "undefined" && document.body && document.body.classList) {
      document.body.classList.toggle("mobile-sheet-open", popoverSheetOpen);
    }
    if (mobileSheetBackdrop) {
      mobileSheetBackdrop.setAttribute("aria-hidden", popoverSheetOpen ? "false" : "true");
    }
    if (!mobileDrawerBackdrop) return;
    const showBackdrop = sidebarOpen || sidecarOpen;
    mobileDrawerBackdrop.classList.toggle("visible", showBackdrop);
    mobileDrawerBackdrop.setAttribute("aria-hidden", showBackdrop ? "false" : "true");
  }

  function openSidecar() {
    if (sidecar) {
      if (isCompactViewport()) closeSidebarDrawer();
      sidecar.classList.remove("collapsed");
      if (toggleSidecarBtn) toggleSidecarBtn.classList.add("active");
      syncSidecarResizerVisibility();
      syncMobileDrawerBackdrop();
    }
  }

  function toggleSidecar() {
    if (!sidecar) return;
    const willOpen = sidecar.classList.contains("collapsed");
    if (willOpen && isCompactViewport()) {
      closeSidebarDrawer();
    }
    const isNowCollapsed = sidecar.classList.toggle("collapsed");
    if (toggleSidecarBtn) {
      toggleSidecarBtn.classList.toggle("active", !isNowCollapsed);
    }
    syncSidecarResizerVisibility();
    syncMobileDrawerBackdrop();
    if (!isNowCollapsed) {
      if (pendingSidecarPdfTarget && pendingSidecarPdfTarget.docId) {
        const { docId, pageNo } = pendingSidecarPdfTarget;
        pendingSidecarPdfTarget = null;
        viewDocumentInSidecar(docId, { preserveTab: false, openIfCollapsed: true, pageNo });
      } else if (state.selectedDocId) {
        viewDocumentInSidecar(state.selectedDocId);
      } else if (state.documents.length > 0) {
        viewDocumentInSidecar(state.documents[0].id);
      }
    }
  }

  function toggleSidebar() {
    if (sidebar) {
      const willOpen = sidebar.classList.contains("collapsed");
      if (willOpen && isCompactViewport()) {
        closeSidecarDrawer();
        if (agentMatrixPopover) agentMatrixPopover.classList.remove("open");
      }
      const isNowCollapsed = sidebar.classList.toggle("collapsed");
      document.body.classList.toggle("sidebar-collapsed", isNowCollapsed);
      if (toggleSidebarBtn) {
        toggleSidebarBtn.classList.toggle("active", !isNowCollapsed);
      }
      const rdmSbBtn = document.getElementById("rdmToggleSidebarBtn");
      if (rdmSbBtn) {
        rdmSbBtn.classList.toggle("active", !isNowCollapsed);
      }
      syncMobileDrawerBackdrop();
    }
  }

  // Initial sync for panel buttons & pane resizers (auto-collapse sidebar drawer on tablet/mobile)
  if (sidebar) {
    if (isCompactViewport()) {
      sidebar.classList.add("collapsed");
    }
    const sbCollapsed = sidebar.classList.contains("collapsed");
    document.body.classList.toggle("sidebar-collapsed", sbCollapsed);
    if (toggleSidebarBtn) toggleSidebarBtn.classList.toggle("active", !sbCollapsed);
    const rdmSbBtn = document.getElementById("rdmToggleSidebarBtn");
    if (rdmSbBtn) rdmSbBtn.classList.toggle("active", !sbCollapsed);
  }
  if (sidecar && toggleSidecarBtn) {
    toggleSidecarBtn.classList.toggle("active", !sidecar.classList.contains("collapsed"));
  }
  initPaneResizers();
  syncMobileDrawerBackdrop();

  if (toggleSidebarBtn) toggleSidebarBtn.addEventListener("click", toggleSidebar);
  if (toggleSidecarBtn) toggleSidecarBtn.addEventListener("click", toggleSidecar);
  if (mobileSidebarCloseBtn) {
    mobileSidebarCloseBtn.addEventListener("click", closeSidebarDrawer);
  }
  if (mobileDrawerBackdrop) {
    mobileDrawerBackdrop.addEventListener("click", () => {
      closeSidebarDrawer();
      closeSidecarDrawer();
      if (agentMatrixPopover) agentMatrixPopover.classList.remove("open");
      syncMobileDrawerBackdrop();
    });
  }
  if (mobileSheetBackdrop) {
    mobileSheetBackdrop.addEventListener("click", () => {
      if (agentMatrixPopover) agentMatrixPopover.classList.remove("open");
      syncMobileDrawerBackdrop();
    });
  }
  if (closeSidecarBtn) {
    closeSidecarBtn.addEventListener("click", () => {
      closeSidecarDrawer();
    });
  }

  // VisualViewport tracking for iOS Safari / Android mobile soft keyboards + responsive PDF sidecar auto-refit
  if (typeof window !== "undefined") {
    const syncMobilePlaceholder = () => {
      if (!promptInput) return;
      if (isPhoneViewport()) {
        promptInput.placeholder = "Hỏi về tài liệu hoặc gõ / chọn lệnh...";
      } else {
        promptInput.placeholder = "Đặt câu hỏi nghiên cứu về tài liệu... (Gõ / để mở danh sách lệnh nhanh: /tom-tat, /so-sanh...)";
      }
    };
    syncMobilePlaceholder();

    let vvRafId = 0;
    const syncVisualViewportNow = () => {
      vvRafId = 0;
      try {
        const rootStyle = document.documentElement.style;
        if (!isCompactViewport()) {
          rootStyle.removeProperty("--vvh");
          rootStyle.removeProperty("--vvt");
          if (document.body && document.body.classList) {
            document.body.classList.remove("mobile-keyboard-open");
          }
          return;
        }
        const vv = window.visualViewport;
        if (vv && vv.height > 180) {
          const vvh = Math.round(vv.height);
          const vvt = Math.max(0, Math.round(vv.offsetTop || 0));
          rootStyle.setProperty("--vvh", `${vvh}px`);
          rootStyle.setProperty("--vvt", `${vvt}px`);
          const layoutH = Number(window.innerHeight || 0);
          const activeTag = document.activeElement && document.activeElement.tagName
            ? document.activeElement.tagName.toLowerCase()
            : "";
          const inputFocused = activeTag === "textarea" || activeTag === "input";
          const kbOpen = Boolean(
            (layoutH > 0 && (layoutH - vvh) > 110) ||
            (inputFocused && vvh < 560 && isPhoneViewport())
          );
          if (document.body && document.body.classList) {
            document.body.classList.toggle("mobile-keyboard-open", kbOpen);
          }
        } else {
          rootStyle.removeProperty("--vvh");
          rootStyle.setProperty("--vvt", "0px");
          if (document.body && document.body.classList) {
            document.body.classList.remove("mobile-keyboard-open");
          }
        }
      } catch (_) {}
    };

    const syncVisualViewportHeight = () => {
      if (vvRafId) return;
      if (typeof requestAnimationFrame === "function") {
        vvRafId = requestAnimationFrame(syncVisualViewportNow);
      } else {
        syncVisualViewportNow();
      }
    };

    if (window.visualViewport && typeof window.visualViewport.addEventListener === "function") {
      window.visualViewport.addEventListener("resize", syncVisualViewportHeight);
      window.visualViewport.addEventListener("scroll", syncVisualViewportHeight);
      syncVisualViewportNow();
    }

    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
      document.addEventListener("focusin", (e) => {
        if (!isCompactViewport()) return;
        const tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : "";
        if (tag === "textarea" || tag === "input") {
          const settle = () => {
            try { if (window.scrollY > 0) window.scrollTo(0, 0); } catch (_) {}
            syncVisualViewportNow();
          };
          setTimeout(settle, 60);
          setTimeout(settle, 260);
        }
      });
      document.addEventListener("focusout", () => {
        if (!isCompactViewport()) return;
        setTimeout(() => {
          try { window.scrollTo(0, 0); } catch (_) {}
          syncVisualViewportNow();
        }, 120);
      });
    }

    let responsiveResizeTimer = null;
    let lastResponsiveWidth = Number(window.innerWidth || 0);
    const handleResponsiveViewportChange = () => {
      syncMobilePlaceholder();
      syncVisualViewportHeight();
      syncMobileDrawerBackdrop();
      const curW = Number(window.innerWidth || 0);
      if (Math.abs(curW - lastResponsiveWidth) >= 24) {
        lastResponsiveWidth = curW;
        if (responsiveResizeTimer) clearTimeout(responsiveResizeTimer);
        responsiveResizeTimer = setTimeout(() => {
          responsiveResizeTimer = null;
          if (
            pdfAutoFitMode &&
            currentPdfDoc &&
            currentPdfUrl &&
            sidecar &&
            !sidecar.classList.contains("collapsed")
          ) {
            renderPdfWithHighlight(currentPdfUrl, highlightedPdfPage || currentPdfPage, currentHighlightPhrase, {
              regions: currentHighlightRegions,
              figureBox: currentFigureBox,
              forceRebuild: true,
            });
          }
        }, 220);
      }
    };
    window.addEventListener("resize", handleResponsiveViewportChange);
    window.addEventListener("orientationchange", () => {
      setTimeout(handleResponsiveViewportChange, 180);
    });
  }

  // Return to main Welcome screen (used by Logo click and "Mới" button)
  function returnToHomeScreen() {
    state.activeSessionId = null;
    state.activeRunId = null;
    localStorage.removeItem("researchdesk_active_run");
    localStorage.removeItem("researchdesk_active_session");
    if (isCompactViewport()) closeSidebarDrawer();
    switchWorkspaceView("research");
    resetToWelcomeScreen();
  }

  if (mobileTopbarBrand) {
    mobileTopbarBrand.addEventListener("click", returnToHomeScreen);
  }

  // Click Logo / Brand -> Return to main Welcome screen
  const brandHomeBtn = document.getElementById("brandHomeBtn") || document.querySelector(".brand-badge");
  if (brandHomeBtn) {
    brandHomeBtn.addEventListener("click", returnToHomeScreen);
    brandHomeBtn.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        returnToHomeScreen();
      }
    });
  }

  // Click "Mới" Button -> Reset session & clear active run
  if (newChatBtn) {
    newChatBtn.addEventListener("click", returnToHomeScreen);
  }

  if (sendBtn) sendBtn.addEventListener("click", handleSendBtnClick);

  if (promptInput) {
    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        if (e.isComposing || e.keyCode === 229) return;
        e.preventDefault();
        if (sendBtn && sendBtn.classList.contains("running")) {
          return;
        }
        submitQuery();
      }
    });

    // Dynamic Send Button State
    promptInput.addEventListener("input", () => {
      promptInput.style.height = "48px";
      promptInput.style.height = Math.min(promptInput.scrollHeight, 140) + "px";
      if (!sendBtn.classList.contains("running")) {
        const hasVal = promptInput.value.trim().length > 0;
        setButtonState(hasVal ? "ready" : "idle");
      }
    });
  }

  suggestionCards.forEach(card => {
    card.addEventListener("click", () => {
      submitQuery(card.dataset.query);
    });
  });

  document.querySelectorAll(".sidecar-tabs .tab-btn").forEach(tab => {
    tab.addEventListener("click", () => {
      switchSidecarTab(tab.dataset.tab);
    });
  });

  // ==================== 8. PDF UPLOAD (REAL-TIME % PROGRESS + ZERO-LATENCY LOCAL PDF CACHE) ====================
  function formatUploadBytes(bytes) {
    const b = Math.max(0, Number(bytes) || 0);
    if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
    if (b >= 1024) return `${Math.round(b / 1024)} KB`;
    return `${b} B`;
  }

  function updateUploadProgressUi({ visible = false, fileName = "", percent = 0, stage = "", stateClass = "" } = {}) {
    const dockBanner = document.getElementById("uploadProgressBanner");
    const dockName = document.getElementById("uploadProgressName");
    const dockPct = document.getElementById("uploadProgressPct");
    const dockFill = document.getElementById("uploadProgressFill");
    const dockStage = document.getElementById("uploadProgressStage");

    const sideBanner = document.getElementById("sidebarUploadProgress");
    const sideName = document.getElementById("sidebarUploadName");
    const sidePct = document.getElementById("sidebarUploadPct");
    const sideFill = document.getElementById("sidebarUploadFill");
    const sideStage = document.getElementById("sidebarUploadStage");

    const clamped = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
    for (const banner of [dockBanner, sideBanner]) {
      if (!banner) continue;
      banner.hidden = !visible;
      banner.classList.remove("is-done", "is-error");
      if (stateClass) banner.classList.add(stateClass);
    }
    if (!visible) return;
    if (dockName && fileName) dockName.textContent = fileName;
    if (sideName && fileName) sideName.textContent = fileName;
    if (dockPct) dockPct.textContent = `${clamped}%`;
    if (sidePct) sidePct.textContent = `${clamped}%`;
    if (dockFill) dockFill.style.width = `${clamped}%`;
    if (sideFill) sideFill.style.width = `${clamped}%`;
    if (dockStage && stage) dockStage.textContent = stage;
    if (sideStage && stage) sideStage.textContent = stage;
  }

  if (uploadPdfBtn && pdfFileInput) {
    uploadPdfBtn.addEventListener("click", () => {
      pdfFileInput.click();
    });

    pdfFileInput.addEventListener("change", async () => {
      const file = pdfFileInput.files[0];
      if (!file) return;

      const originalBtnHtml = uploadPdfBtn.innerHTML;
      const clientUploadId = `upl_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
      const displayTitle = `${file.name} (${formatUploadBytes(file.size)})`;
      let displayedPct = 1;
      let uploadPollTimer = null;
      let hideBannerTimer = null;

      const setBtnPct = (pct) => {
        const p = Math.max(0, Math.min(100, Math.round(pct)));
        uploadPdfBtn.classList.add("is-uploading");
        uploadPdfBtn.innerHTML = `
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" class="animate-spin"><circle cx="12" cy="12" r="9" stroke-dasharray="42" stroke-dashoffset="12"></circle></svg>
          <span>${p}%</span>
        `;
      };

      if (document.body) document.body.classList.add("rd-busy-upload");
      uploadPdfBtn.disabled = true;
      setBtnPct(1);
      updateUploadProgressUi({
        visible: true,
        fileName: displayTitle,
        percent: 1,
        stage: "Đang khởi tạo kết nối tải tệp...",
      });

      // Pre-parse local PDF bytes in browser memory while network upload runs so viewing is 0ms after upload!
      const isPdfFile = /\.pdf$/i.test(file.name || "") || file.type === "application/pdf";
      const localPdfPromise = (isPdfFile && typeof window.pdfjsLib !== "undefined" && typeof file.arrayBuffer === "function")
        ? (async () => {
            try {
              window.pdfjsLib.GlobalWorkerOptions.workerSrc = "assets/vendor/pdf.worker.min.js";
              const buf = await file.arrayBuffer();
              const task = window.pdfjsLib.getDocument({ data: new Uint8Array(buf) });
              return await task.promise;
            } catch (_) {
              return null;
            }
          })()
        : Promise.resolve(null);

      const startBackendIndexingPoll = () => {
        if (uploadPollTimer) return;
        uploadPollTimer = setInterval(async () => {
          try {
            const stRes = await fetch(`/api/uploads/${encodeURIComponent(clientUploadId)}`, {
              headers: getApiHeaders(),
            });
            if (stRes.ok) {
              const st = await stRes.json();
              const srvPct = Number(st?.percent || 0);
              if (srvPct > displayedPct && srvPct < 100) {
                displayedPct = srvPct;
              } else if (displayedPct < 95) {
                displayedPct = Math.min(95, displayedPct + 2);
              }
              const stageText = st?.stage_label || (
                st?.status === "persisting"
                  ? "Đang lưu chỉ mục tài liệu..."
                  : "Đang bóc tách bố cục, bảng biểu & lập chỉ mục PDF..."
              );
              setBtnPct(displayedPct);
              updateUploadProgressUi({
                visible: true,
                fileName: displayTitle,
                percent: displayedPct,
                stage: stageText,
              });
            }
          } catch (_) {
            if (displayedPct < 94) {
              displayedPct = Math.min(94, displayedPct + 1);
              setBtnPct(displayedPct);
              updateUploadProgressUi({
                visible: true,
                fileName: displayTitle,
                percent: displayedPct,
                stage: "Đang phân tích cấu trúc & lập chỉ mục PDF trên máy chủ...",
              });
            }
          }
        }, 550);
      };

      try {
        const data = await new Promise((resolve, reject) => {
          const xhr = new XMLHttpRequest();
          xhr.open("POST", `/api/documents/upload?upload_id=${encodeURIComponent(clientUploadId)}`, true);
          xhr.withCredentials = true;
          const hdrs = getApiHeaders();
          Object.entries(hdrs || {}).forEach(([k, v]) => {
            if (v !== undefined && v !== null && k.toLowerCase() !== "content-type") {
              xhr.setRequestHeader(k, String(v));
            }
          });

          xhr.upload.onprogress = (ev) => {
            if (ev.lengthComputable && ev.total > 0) {
              const ratio = Math.min(1, Math.max(0, ev.loaded / ev.total));
              // Network upload covers 1% -> 56%; server hashing/PyMuPDF indexing covers 57% -> 100%
              const mapped = Math.max(displayedPct, Math.min(56, Math.max(2, Math.round(ratio * 56))));
              displayedPct = mapped;
              setBtnPct(displayedPct);
              const stageMsg = ratio < 1
                ? `Đang tải tệp lên máy chủ (${formatUploadBytes(ev.loaded)} / ${formatUploadBytes(ev.total)})...`
                : "Đã truyền xong tệp · Đang phân tích & lập chỉ mục PDF...";
              updateUploadProgressUi({
                visible: true,
                fileName: displayTitle,
                percent: displayedPct,
                stage: stageMsg,
              });
              if (ratio >= 0.99) startBackendIndexingPoll();
            }
          };

          xhr.upload.onload = () => {
            if (displayedPct < 58) displayedPct = 58;
            setBtnPct(displayedPct);
            updateUploadProgressUi({
              visible: true,
              fileName: displayTitle,
              percent: displayedPct,
              stage: "Đang bóc tách bố cục, bảng biểu & công thức PDF...",
            });
            startBackendIndexingPoll();
          };

          xhr.onerror = () => reject(new Error("Mất kết nối mạng khi tải tệp lên."));
          xhr.onabort = () => reject(new Error("Đã hủy tải tệp lên."));
          xhr.onload = () => {
            let parsed = null;
            try { parsed = JSON.parse(xhr.responseText || "{}"); } catch (_) {}
            if (xhr.status >= 200 && xhr.status < 300 && parsed) {
              resolve(parsed);
            } else {
              const detail = (parsed && parsed.detail) ? parsed.detail : `HTTP ${xhr.status}`;
              reject(new Error(detail));
            }
          };

          const formData = new FormData();
          formData.append("file", file);
          xhr.send(formData);
        });

        if (uploadPollTimer) {
          clearInterval(uploadPollTimer);
          uploadPollTimer = null;
        }

        setBtnPct(100);
        updateUploadProgressUi({
          visible: true,
          fileName: displayTitle,
          percent: 100,
          stage: "100% • Đã tải lên & lập chỉ mục thành công!",
          stateClass: "is-done",
        });

        const [localPdfDoc] = await Promise.all([
          localPdfPromise,
          loadDocuments(),
        ]);

        if (data.document && data.document.id) {
          const uploadedId = data.document.id;
          const uploadedSha = data.sha256 || data.document.document_sha256 || data.document.sha256 || null;
          if (localPdfDoc) {
            const canonicalUrl = documentFileUrl(uploadedId, uploadedSha);
            cachePdfDocument(canonicalUrl, localPdfDoc);
          }
          state.selectedDocId = uploadedId;
          state.checkedDocIds.add(uploadedId);
          if (activeDocName) activeDocName.textContent = data.document.name;
          renderDocuments();
          viewDocumentInSidecar(uploadedId, { preserveTab: false, openIfCollapsed: true, pageNo: 1 }).catch(() => {});
          showToast(`Đã tải lên "${data.document.name}"`, "success");
        }
        hideBannerTimer = setTimeout(() => {
          updateUploadProgressUi({ visible: false });
        }, 2200);
      } catch (err) {
        if (uploadPollTimer) {
          clearInterval(uploadPollTimer);
          uploadPollTimer = null;
        }
        console.error("PDF Upload Error:", err);
        updateUploadProgressUi({
          visible: true,
          fileName: displayTitle,
          percent: displayedPct,
          stage: "Lỗi tải lên: " + err.message,
          stateClass: "is-error",
        });
        hideBannerTimer = setTimeout(() => {
          updateUploadProgressUi({ visible: false });
        }, 4200);
        showToast("Lỗi khi tải tệp lên: " + err.message, "error", 3600);
      } finally {
        if (uploadPollTimer) {
          clearInterval(uploadPollTimer);
          uploadPollTimer = null;
        }
        if (document.body) document.body.classList.remove("rd-busy-upload");
        uploadPdfBtn.classList.remove("is-uploading");
        uploadPdfBtn.innerHTML = originalBtnHtml;
        uploadPdfBtn.style.opacity = "1";
        uploadPdfBtn.disabled = false;
        pdfFileInput.value = "";
        void hideBannerTimer;
      }
    });
  }

  // ==================== 9. MODEL POPOVER (TOP-LEVEL PORTAL) ====================
  // Portal #agentMatrixPopover & #mobileSheetBackdrop directly onto document.body so they sit cleanly
  // above .winter-snow-cap, #winter-snow-canvas, and .input-dock-mono backdrop-filter stacking contexts.
  if (mobileSheetBackdrop && mobileSheetBackdrop.parentElement !== document.body) {
    document.body.appendChild(mobileSheetBackdrop);
  }
  if (agentMatrixPopover && agentMatrixPopover.parentElement !== document.body) {
    document.body.appendChild(agentMatrixPopover);
  }

  function positionAgentMatrixPopover() {
    if (!agentMatrixPopover || !agentMatrixPopover.classList.contains("open")) return;
    if (isPhoneViewport()) {
      agentMatrixPopover.style.left = "";
      agentMatrixPopover.style.bottom = "";
      agentMatrixPopover.style.top = "";
      agentMatrixPopover.style.width = "";
      agentMatrixPopover.style.maxHeight = "";
      return;
    }
    const anchorRect = modelDropdownBtn.getBoundingClientRect();
    const targetW = Math.max(360, Math.min(486, Math.floor(window.innerWidth - 28)));
    const clampedLeft = Math.max(12, Math.min(anchorRect.left, window.innerWidth - targetW - 12));
    const bottomPx = Math.max(12, Math.round(window.innerHeight - anchorRect.top + 12));
    const availTop = Math.max(260, anchorRect.top - 24);
    agentMatrixPopover.style.top = "auto";
    agentMatrixPopover.style.left = `${Math.round(clampedLeft)}px`;
    agentMatrixPopover.style.bottom = `${bottomPx}px`;
    agentMatrixPopover.style.width = `${targetW}px`;
    agentMatrixPopover.style.maxHeight = `${Math.min(640, Math.floor(availTop))}px`;
  }

  if (modelDropdownBtn && agentMatrixPopover) {
    modelDropdownBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      agentMatrixPopover.classList.toggle("open");
      if (agentMatrixPopover.classList.contains("open")) {
        if (isCompactViewport()) {
          closeSidebarDrawer();
          closeSidecarDrawer();
        }
        if (isPhoneViewport()) {
          agentMatrixPopover.scrollTop = 0;
        }
        positionAgentMatrixPopover();
        updateGeminiUsageBadge();
        checkKaggleStatus();
        if (!state.cloudServerMode) {
          checkOllamaStatus();
        }
      }
      syncMobileDrawerBackdrop();
    });

    window.addEventListener("resize", () => {
      if (agentMatrixPopover.classList.contains("open")) {
        positionAgentMatrixPopover();
      }
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && agentMatrixPopover.classList.contains("open")) {
        agentMatrixPopover.classList.remove("open");
        syncMobileDrawerBackdrop();
      }
    });

    if (closePopoverBtn) {
      closePopoverBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        agentMatrixPopover.classList.remove("open");
        syncMobileDrawerBackdrop();
      });
    }

    document.addEventListener("click", (e) => {
      if (!agentMatrixPopover.contains(e.target) && !modelDropdownBtn.contains(e.target)) {
        if (agentMatrixPopover.classList.contains("open")) {
          agentMatrixPopover.classList.remove("open");
          syncMobileDrawerBackdrop();
        }
      }
    });
  }

  // ==================== 10. SYSTEM CONFIG & CLOUD SERVER MODE ====================
  const CLOUD_ALLOWED_MODES = new Set(["hybrid", "gemini"]);

  function sanitizeCloudMode(mode) {
    const clean = (mode || "").toLowerCase().trim();
    if (clean === "gemini" || clean === "api") return "gemini";
    return "hybrid";
  }

  function applyCloudServerModeUI(isCloud) {
    state.cloudServerMode = Boolean(isCloud);
    if (document.body) {
      document.body.classList.toggle("cloud-server-mode", state.cloudServerMode);
    }
    if (agentMatrixPopover) {
      agentMatrixPopover.classList.toggle("cloud-server-mode", state.cloudServerMode);
    }
    if (!state.cloudServerMode) return;

    // Physically strip non-cloud options from per-agent <select> so iOS Safari native wheel pickers
    // ONLY show the 2 server-supported modes (Hybrid Modal GPU + Gemini, and Gemini API).
    document.querySelectorAll(".agent-model-select").forEach(select => {
      const prevVal = select.value;
      Array.from(select.options).forEach(opt => {
        if (!CLOUD_ALLOWED_MODES.has(opt.value)) {
          opt.remove();
        }
      });
      Array.from(select.options).forEach(opt => {
        if (opt.value === "hybrid") {
          opt.disabled = false;
          opt.textContent = "Hybrid (Modal GPU + Gemini)";
        } else if (opt.value === "gemini") {
          opt.disabled = false;
          opt.textContent = "Gemini API";
        }
      });
      // Reorder so Hybrid appears first, then Gemini API
      const hybridOpt = Array.from(select.options).find(o => o.value === "hybrid");
      if (hybridOpt && select.firstElementChild !== hybridOpt) {
        select.insertBefore(hybridOpt, select.firstElementChild);
      }
      select.value = sanitizeCloudMode(prevVal);
    });

    const helpEl = document.getElementById("kaggleConfigHelp");
    if (helpEl) {
      helpEl.textContent =
        "Cụm GPU L4 Serverless trên Modal: Qwen3-Embedding-8B · Reranker-4B LoRA · XLM-R NLI · Qwen3-32B (ngủ $0 khi rảnh).";
    }
    const hybridQuickSub = document.getElementById("hybridQuickSub");
    if (hybridQuickSub) {
      hybridQuickSub.textContent = "Modal GPU + Gemini";
    }
  }

  function updateModelOptionsAvailability(isKaggleOnline, isGeminiOnline, isOllamaOnline) {
    if (isKaggleOnline !== undefined) state.isKaggleOnline = Boolean(isKaggleOnline);
    if (isGeminiOnline !== undefined) state.isGeminiOnline = Boolean(isGeminiOnline);
    if (isOllamaOnline !== undefined) state.isOllamaOnline = Boolean(isOllamaOnline);

    // 1. Cập nhật các nút Quick Select (Chỉ làm mờ và chặn các chế độ phụ thuộc tuyệt đối vào Kaggle GPU)
    const gpuButtons = document.querySelectorAll('.quick-select-btn[data-mode="gpu_finetune"], .quick-select-btn[data-mode="gpu_max"]');
    gpuButtons.forEach(btn => {
      if (!state.isKaggleOnline) {
        btn.classList.add("mode-offline-dimmed");
        btn.classList.remove("active");
        btn.title = "⚠️ Cụm Kaggle GPU chưa kết nối (Offline). Hãy khởi động Kaggle và nhập URL để kích hoạt.";
      } else {
        btn.classList.remove("mode-offline-dimmed");
      }
    });

    // Hybrid luôn khả dụng (tự điều phối Modal/Kaggle GPU khi Online, hoặc Gemini API dự phòng khi GPU ngủ)
    const hybridBtn = document.querySelector('.quick-select-btn[data-mode="hybrid"]');
    if (hybridBtn) {
      hybridBtn.classList.remove("mode-offline-dimmed");
      hybridBtn.title = state.cloudServerMode
        ? "Hybrid tối ưu (Kết hợp Gemini API + cụm GPU Modal L4: Qwen3-8B, Reranker-4B LoRA, XLM-R NLI, Qwen3-32B)"
        : (state.isKaggleOnline
            ? "Hybrid (Kaggle GPU + Gemini/CPU — Đang sẵn sàng đầy đủ)"
            : "Hybrid (Tự động chuyển sang Gemini API + CPU cục bộ khi Kaggle GPU tắt)");
    }

    // Cập nhật trạng thái GPU Max (Khi Online nhưng chưa tiến hành hoán đổi VRAM sang 32B)
    const gpuMaxBtn = document.querySelector('.quick-select-btn[data-mode="gpu_max"]');
    if (gpuMaxBtn) {
      if (state.isKaggleOnline && !isGpuMaxActive) {
        gpuMaxBtn.classList.add("gpu-max-unswapped");
        gpuMaxBtn.title = "⚡ GPU Max (Đại mô hình 32B AWQ - Nhấp để tiến hành hoán đổi VRAM)";
      } else {
        gpuMaxBtn.classList.remove("gpu-max-unswapped");
        if (state.isKaggleOnline && isGpuMaxActive) {
          gpuMaxBtn.title = "GPU Max (Đang hoạt động trên 32GB VRAM)";
        }
      }
    }

    const cpuMaxBtn = document.querySelector('.quick-select-btn[data-mode="cpu_max"]');
    const cpuMaxSplit = document.getElementById("cpuMaxSplit");
    if (cpuMaxBtn && cpuMaxSplit) {
      if (!state.isOllamaOnline) {
        cpuMaxSplit.classList.add("mode-offline-dimmed");
        cpuMaxBtn.classList.add("mode-offline-dimmed");
        cpuMaxBtn.classList.remove("active");
        cpuMaxBtn.title = "⚠️ Máy chủ Ollama CPU Max đang TẮT (OFF). Hãy nhấn nút [OFF] màu đỏ bên cạnh để bật.";
      } else {
        cpuMaxSplit.classList.remove("mode-offline-dimmed");
        cpuMaxBtn.classList.remove("mode-offline-dimmed");
        cpuMaxBtn.title = "Áp dụng CPU Max cho toàn bộ 5 Agent";
      }
    }

    // 2. Cập nhật thẻ select của từng Agent
    agentModelSelects.forEach(select => {
      const options = select.options;
      for (let i = 0; i < options.length; i++) {
        const opt = options[i];
        if (opt.value.startsWith("kaggle") || opt.value.startsWith("gpu")) {
          opt.disabled = !state.isKaggleOnline;
          if (!state.isKaggleOnline) {
            opt.dataset.connected = "false";
            opt.classList.add("model-option-disabled");
            if (!opt.textContent.includes("(Chưa kết nối)")) {
              opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Chưa kết nối)";
            }
          } else {
            opt.dataset.connected = "true";
            opt.classList.remove("model-option-disabled");
            opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Sẵn sàng)";
          }
        } else if (opt.value === "hybrid") {
          opt.disabled = false;
          opt.dataset.connected = "true";
          opt.classList.remove("model-option-disabled");
          opt.textContent = state.cloudServerMode
            ? "Hybrid (Modal GPU + Gemini)"
            : (state.isKaggleOnline ? "Hybrid (GPU + API)" : "Hybrid (API + CPU)");
        } else if (opt.value === "cpu_max") {
          opt.disabled = !state.isOllamaOnline;
          if (!state.isOllamaOnline) {
            opt.classList.add("model-option-disabled");
            if (!opt.textContent.includes("(Đang tắt)")) {
              opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Đang tắt)";
            }
          } else {
            opt.classList.remove("model-option-disabled");
            opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Sẵn sàng)";
          }
        } else if (opt.value === "gemini") {
          opt.disabled = false;
          if (state.cloudServerMode) {
            opt.dataset.connected = "true";
            opt.classList.remove("model-option-disabled");
            opt.textContent = "Gemini API";
          } else if (!isGeminiOnline) {
            opt.dataset.connected = "false";
            opt.classList.add("model-option-disabled");
            if (!opt.textContent.includes("(Chưa kết nối)")) {
              opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Chưa kết nối)";
            }
          } else {
            opt.dataset.connected = "true";
            opt.classList.remove("model-option-disabled");
            opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Sẵn sàng)";
          }
        } else if (opt.value === "cpu_min") {
          opt.disabled = false;
          opt.dataset.connected = "true";
          opt.classList.remove("model-option-disabled");
        }
      }

      // Tự động fallback nhẹ nếu option GPU thuần hiện tại đang bị disabled (giữ nguyên rag_preferred_mode)
      const curOpt = select.options[select.selectedIndex];
      if (curOpt && curOpt.disabled) {
        if (state.cloudServerMode) {
          select.value = "hybrid";
        } else {
          const preferred = localStorage.getItem("rag_preferred_mode");
          select.value = preferred === "hybrid" ? "hybrid" : "cpu_min";
        }
      }
    });

    syncModelLabelsFromDropdowns();
  }

  // ==================== GEMINI USAGE QUOTA TRACKER ====================
  let lastGeminiBadge = "0 / 1.500";

  function getSelectedAgentModes() {
    const modes = {};
    document.querySelectorAll(".agent-model-select").forEach(select => {
      const key = select.dataset.agent;
      if (key && select.value) {
        modes[key] = select.value;
      }
    });
    return modes;
  }

  function isCustomAgentMix() {
    const selects = Array.from(document.querySelectorAll(".agent-model-select"));
    if (selects.length === 0) return false;
    const firstVal = selects[0].value;
    return !firstVal || !selects.every(s => s.value === firstVal);
  }

  function getCurrentSelectedMode() {
    const selects = Array.from(document.querySelectorAll(".agent-model-select"));
    if (selects.length > 0) {
      const firstVal = selects[0].value;
      if (firstVal && selects.every(s => s.value === firstVal)) {
        return state.cloudServerMode ? sanitizeCloudMode(firstVal) : firstVal;
      }
    }
    const stored = localStorage.getItem("rag_preferred_mode");
    if (state.cloudServerMode) {
      return sanitizeCloudMode(stored || "hybrid");
    }
    return stored || "cpu_min";
  }

  function syncModelLabelsFromDropdowns() {
    const selects = Array.from(document.querySelectorAll(".agent-model-select"));
    if (!selects.length) return;
    const allValues = selects.map(s => s.value);
    const allSame = allValues.every(v => v === allValues[0]);

    if (allSame) {
      const mode = allValues[0];
      const label = MODE_LABELS[mode] || mode;
      quickSelectBtns.forEach(btn => {
        const btnMode = btn.dataset.mode;
        const isOffline = btn.classList.contains("mode-offline-dimmed") || (btn.parentElement && btn.parentElement.classList.contains("mode-offline-dimmed"));
        btn.classList.toggle("active", btnMode === mode && !isOffline);
      });
      if (quickActivePill) quickActivePill.textContent = label;
      if (activeModelLabel) activeModelLabel.textContent = label;
    } else {
      quickSelectBtns.forEach(btn => btn.classList.remove("active"));
      if (quickActivePill) quickActivePill.textContent = "Tùy biến";
      if (activeModelLabel) activeModelLabel.textContent = "Tùy biến";
    }
    updateGeminiPillVisibility();
  }

  function updateGeminiPillVisibility() {
    const geminiPillBadge = document.getElementById("geminiPillBadge");
    if (!geminiPillBadge) return;
    const anyGeminiSelected = Array.from(document.querySelectorAll(".agent-model-select")).some(s => s.value === "gemini");
    geminiPillBadge.style.display = anyGeminiSelected ? "inline-flex" : "none";
    if (lastGeminiBadge) {
      geminiPillBadge.textContent = lastGeminiBadge;
    }
  }

  async function updateGeminiUsageBadge() {
    try {
      const res = await fetch("/api/config/gemini-usage", { cache: "no-store" });
      if (res.status === 401) {
        window.location.reload();
        return;
      }
      if (!res.ok) return;
      const data = await res.json();
      const used = Number(data.used) || 0;
      const limit = Number(data.limit) || 1500;
      const remaining = data.remaining !== undefined ? Number(data.remaining) : Math.max(0, limit - used);
      const limitFormatted = limit.toLocaleString("vi-VN");
      lastGeminiBadge = data.badge || `${used} / ${limitFormatted}`;
      const tooltipText = `Hôm nay (${data.date || "Hôm nay"}): Đã dùng ${used} / ${limitFormatted} lượt gọi Gemini API (Còn lại: ${remaining} lượt)`;
      
      const popoverBadge = document.getElementById("geminiPopoverBadge");
      if (popoverBadge) {
        popoverBadge.textContent = lastGeminiBadge;
        popoverBadge.title = tooltipText;
      }
      
      const pillBadge = document.getElementById("geminiPillBadge");
      if (pillBadge) {
        pillBadge.textContent = lastGeminiBadge;
        pillBadge.title = tooltipText;
      }
      updateGeminiPillVisibility();
    } catch (e) {
      console.warn("Failed to update Gemini usage:", e);
    }
  }

  // Ollama CPU Status Check & 1-Click Power Button (top-level scope inside DOMContentLoaded)
  const ollamaToggleBtn = document.getElementById("ollamaToggleBtn");

  async function checkOllamaStatus() {
    if (!ollamaToggleBtn) return false;
    if (state.publicDemoMode && !state.adminAccess) {
      state.isOllamaOnline = false;
      ollamaToggleBtn.className = "split-action-btn offline";
      ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
      ollamaToggleBtn.title = "CPU Max cục bộ tắt trong chế độ Demo Cloud.";
      updateModelOptionsAvailability(state.isKaggleOnline, state.isGeminiOnline, false);
      return false;
    }
    try {
      const res = await fetch("/api/config/local-cpu/test");
      const data = await res.json();
      const isOnline = Boolean(data.is_online);
      state.isOllamaOnline = isOnline;
      if (isOnline) {
        ollamaToggleBtn.className = "split-action-btn online";
        ollamaToggleBtn.innerHTML = '<span class="action-text">ON</span>';
        ollamaToggleBtn.title = "Ollama CPU đang chạy (Online).";
      } else {
        ollamaToggleBtn.className = "split-action-btn offline";
        ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
        ollamaToggleBtn.title = "Ollama CPU chưa bật. Nhấp để bật ngay.";
      }
      updateModelOptionsAvailability(state.isKaggleOnline, state.isGeminiOnline, isOnline);
      return isOnline;
    } catch (e) {
      state.isOllamaOnline = false;
      if (ollamaToggleBtn) {
        ollamaToggleBtn.className = "split-action-btn offline";
        ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
        ollamaToggleBtn.title = "Chưa kết nối server CPU. Nhấp để bật.";
      }
      updateModelOptionsAvailability(state.isKaggleOnline, state.isGeminiOnline, false);
      return false;
    }
  }

  if (ollamaToggleBtn) {
    ollamaToggleBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      e.preventDefault();

      ollamaToggleBtn.className = "split-action-btn loading";
      ollamaToggleBtn.innerHTML = '<span class="action-text">...</span>';
      ollamaToggleBtn.disabled = true;

      try {
        const res = await fetch("/api/config/local-cpu/start", { method: "POST" });
        const data = await res.json();

        if (data.is_online) {
          ollamaToggleBtn.className = "split-action-btn online";
          ollamaToggleBtn.innerHTML = '<span class="action-text">ON</span>';
          ollamaToggleBtn.title = "Ollama CPU đang chạy (Online)";
          state.isOllamaOnline = true;
          updateModelOptionsAvailability(undefined, undefined, true);
          setAllAgentsMode("cpu_max");
          showToast(data.message || "Đã khởi động Ollama CPU thành công.", "success");
        } else {
          ollamaToggleBtn.className = "split-action-btn offline";
          ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
          showToast(data.message || "Chưa thể khởi động Ollama tự động. Hãy chạy 'ollama serve' trong terminal.", "warn", 4000);
        }
      } catch (err) {
        ollamaToggleBtn.className = "split-action-btn offline";
        ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
        showToast("Lỗi khi yêu cầu bật Ollama: " + err.message, "error", 3600);
      } finally {
        ollamaToggleBtn.disabled = false;
      }
    });
  }

  async function refreshByokQuotaBadge() {
    const badge = document.getElementById("byokQuotaBadge");
    if (!badge) return;
    const hasByok = Boolean(getStoredByokGeminiKey());
    try {
      const res = await fetch("/api/config/quota-status", {
        cache: "no-store",
        headers: getApiHeaders(),
      });
      if (!res.ok) return;
      const q = await res.json();
      badge.classList.remove("byok-active", "fallback-active");
      if (hasByok || q.byok_active_in_request) {
        badge.textContent = "Đang dùng Key cá nhân (Không giới hạn)";
        badge.classList.add("byok-active");
        return;
      }
      if (Number(q.daily_limit) > 0) {
        const rem = Number(q.remaining_free_today ?? 0);
        if (rem > 0) {
          badge.textContent = `Key máy chủ (còn ${rem}/${q.daily_limit} lượt hôm nay)`;
        } else if (q.qwen_fallback_available) {
          badge.textContent = "Hết lượt miễn phí • Dự phòng Qwen3-32B";
          badge.classList.add("fallback-active");
        } else {
          badge.textContent = `Hết lượt miễn phí (0/${q.daily_limit})`;
          badge.classList.add("fallback-active");
        }
      } else {
        badge.textContent = "Key máy chủ";
      }
    } catch (_) {
      if (hasByok) {
        badge.textContent = "Đang dùng Key cá nhân (Không giới hạn)";
        badge.classList.add("byok-active");
      }
    }
  }

  function initByokAndWarmupControls() {
    const byokInput = document.getElementById("byokGeminiKeyInput");
    const toggleBtn = document.getElementById("toggleByokVisBtn");
    const saveByokBtn = document.getElementById("saveByokBtn");
    const clearByokBtn = document.getElementById("clearByokBtn");
    const warmupBtn = document.getElementById("warmupGpuBtn");

    if (byokInput) {
      byokInput.value = getStoredByokGeminiKey();
    }
    if (toggleBtn && byokInput) {
      toggleBtn.addEventListener("click", () => {
        const showing = byokInput.type === "text";
        byokInput.type = showing ? "password" : "text";
        toggleBtn.textContent = showing ? "Hiện" : "Ẩn";
      });
    }
    if (saveByokBtn && byokInput) {
      saveByokBtn.addEventListener("click", () => {
        const val = (byokInput.value || "").trim();
        if (!val) {
          showToast("Vui lòng dán Gemini API Key (hoặc bấm Xóa để dùng lại key máy chủ).", "warn", 3000);
          return;
        }
        if (val.length < 20 || /\s/.test(val)) {
          showToast("Định dạng Gemini API Key chưa hợp lệ (không có khoảng trắng, tối thiểu 20 ký tự).", "warn", 3400);
          return;
        }
        try {
          localStorage.setItem(BYOK_STORAGE_KEY, val);
        } catch (_) {}
        showToast("Đã lưu Gemini API Key cá nhân trên trình duyệt (chỉ dùng cho lượt hỏi của bạn).", "success", 3200);
        refreshByokQuotaBadge();
      });
    }
    if (clearByokBtn && byokInput) {
      clearByokBtn.addEventListener("click", () => {
        byokInput.value = "";
        try {
          localStorage.removeItem(BYOK_STORAGE_KEY);
        } catch (_) {}
        showToast("Đã xóa Gemini API Key cá nhân — quay lại dùng key máy chủ.", "info", 2800);
        refreshByokQuotaBadge();
      });
    }
    if (warmupBtn) {
      warmupBtn.addEventListener("click", async () => {
        warmupBtn.disabled = true;
        const prev = warmupBtn.textContent;
        warmupBtn.textContent = "Đang thức...";
        showToast("Đang đánh thức GPU L4 trên Modal (~30–60 giây lần đầu)...", "info", 4500);
        try {
          const res = await fetch("/api/remote/warmup", {
            method: "POST",
            headers: getApiHeaders(),
          });
          const data = await res.json();
          if (res.ok && data.is_online) {
            state.isKaggleOnline = true;
            if (kaggleStatusBadge) {
              kaggleStatusBadge.textContent = "Online";
              kaggleStatusBadge.className = "kaggle-status-badge online";
            }
            updateModelOptionsAvailability(true, state.isGeminiOnline, state.isOllamaOnline);
            showToast(`GPU L4 đã sẵn sàng sau ${data.elapsed_seconds || "?"}s!`, "success", 3200);
          } else {
            showToast(data.detail || "GPU server chưa sẵn sàng.", "warn", 4000);
          }
        } catch (err) {
          showToast("Không đánh thức được GPU server: " + err.message, "error", 3800);
        } finally {
          warmupBtn.textContent = prev;
          warmupBtn.disabled = false;
        }
      });
    }
  }

  let backgroundPollingStarted = false;

  async function loadSystemConfig() {
    try {
      const res = await fetch("/api/config");
      const config = await res.json();

      state.serverlessRemote = Boolean(config.serverless_remote);
      if (config.public_demo_mode) {
        state.publicDemoMode = true;
      }
      const isCloudServer = Boolean(config.cloud_server_mode || config.serverless_remote || config.public_demo_mode);
      applyCloudServerModeUI(isCloudServer);

      if (config.remote_worker && config.remote_worker !== "Local API" && kaggleUrlInput) {
        kaggleUrlInput.value = config.remote_worker;
      }

      // Public Demo Mode UI guard: hide admin-only config edits & bulk deletions for guests
      if (state.publicDemoMode && !state.adminAccess) {
        if (kaggleUrlInput) kaggleUrlInput.disabled = true;
        if (saveKaggleBtn) saveKaggleBtn.hidden = true;
        if (clearAllHistoryBtn) clearAllHistoryBtn.hidden = true;
        if (deleteDocsBtn) deleteDocsBtn.hidden = true;
        const noticeEl = document.getElementById("publicDemoNotice");
        if (noticeEl) noticeEl.hidden = false;
      }

      initByokAndWarmupControls();
      await checkKaggleStatus();

      // Zero-Idle-Burn: NEVER run background 15s polling loops on Modal Serverless / Public Cloud
      // (otherwise an idle browser tab would keep WebApp CPU or GPU L4 awake 24/7).
      const allowBackgroundPolling = !state.serverlessRemote && !state.publicDemoMode;
      if (allowBackgroundPolling && !backgroundPollingStarted) {
        backgroundPollingStarted = true;
        window.addEventListener("focus", () => {
          checkKaggleStatus();
          checkOllamaStatus();
        });
        setInterval(() => {
          checkKaggleStatus();
          checkOllamaStatus();
        }, 15000);
        setInterval(updateGeminiUsageBadge, 15000);
        checkOllamaStatus();
      } else if (!state.publicDemoMode && !state.cloudServerMode) {
        checkOllamaStatus();
      }

      // Khôi phục cấu hình từng Agent (Tùy biến) nếu người dùng đã chỉnh tay, ngược lại khôi phục preset chung
      let restoredCustom = false;
      try {
        const rawCustom = localStorage.getItem("rag_custom_agent_modes");
        if (rawCustom) {
          const parsed = JSON.parse(rawCustom);
          if (parsed && typeof parsed === "object" && Object.keys(parsed).length > 0) {
            document.querySelectorAll(".agent-model-select").forEach(select => {
              const key = select.dataset.agent;
              let val = parsed[key];
              if (state.cloudServerMode) {
                val = sanitizeCloudMode(val);
              } else {
                if (val === "gpu_ft" || val === "kaggle_fn" || val === "fn" || val === "ft") {
                  val = "gpu_finetune";
                }
                if (val === "gpu_max" && !isGpuMaxActive) {
                  val = state.isKaggleOnline ? "gpu_finetune" : "hybrid";
                }
              }
              if (val && Array.from(select.options).some(o => o.value === val)) {
                select.value = val;
              }
            });
            syncModelLabelsFromDropdowns();
            if (state.cloudServerMode) {
              try {
                if (isCustomAgentMix()) {
                  localStorage.setItem("rag_custom_agent_modes", JSON.stringify(getSelectedAgentModes()));
                } else {
                  localStorage.removeItem("rag_custom_agent_modes");
                  localStorage.setItem("rag_preferred_mode", getCurrentSelectedMode());
                }
              } catch (_) {}
            }
            if (!state.publicDemoMode || state.adminAccess) {
              await fetch("/api/config/agents", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ agent_modes: getSelectedAgentModes() }),
              });
            }
            restoredCustom = true;
          }
        }
      } catch (_) {}
      if (!restoredCustom) {
        let savedMode = localStorage.getItem("rag_preferred_mode") || "hybrid";
        if (state.cloudServerMode) {
          savedMode = sanitizeCloudMode(savedMode);
        } else {
          if (savedMode === "gpu_ft" || savedMode === "kaggle_fn" || savedMode === "fn" || savedMode === "ft") {
            savedMode = "gpu_finetune";
          }
          if (savedMode === "gpu_max" && !isGpuMaxActive) {
            savedMode = state.isKaggleOnline ? "gpu_finetune" : "hybrid";
          }
        }
        await setAllAgentsMode(savedMode);
      }
      await updateGeminiUsageBadge();
      await refreshByokQuotaBadge();
    } catch (e) {
      console.warn("Failed to load /api/config:", e);
    }
  }

  let kaggleFailCount = 0;

  async function checkKaggleStatus() {
    try {
      const res = await fetch("/api/config/remote-url/test");
      const data = await res.json();
      const isOnline = Boolean(data.is_online);
      if (isOnline) {
        kaggleFailCount = 0;
        state.isKaggleOnline = true;
        const activeMode = (data.active_mode || (data.raw_health && data.raw_health.active_mode) || "").toLowerCase();
        isGpuMaxActive = Boolean(activeMode === "gpu_max");
        if (kaggleStatusBadge) {
          if (data.standby) {
            kaggleStatusBadge.textContent = "Standby ($0)";
            kaggleStatusBadge.className = "kaggle-status-badge online standby";
          } else {
            kaggleStatusBadge.textContent = "Online";
            kaggleStatusBadge.className = "kaggle-status-badge online";
          }
        }
        updateGpuMutualExclusionUI(isGpuMaxActive);
        updateModelOptionsAvailability(true, state.isGeminiOnline, state.isOllamaOnline);
        return true;
      }

      kaggleFailCount += 1;
      if (state.isKaggleOnline && kaggleFailCount < 3) {
        return true;
      }

      state.isKaggleOnline = false;
      isGpuMaxActive = false;
      if (kaggleStatusBadge) {
        kaggleStatusBadge.textContent = "Offline";
        kaggleStatusBadge.className = "kaggle-status-badge";
      }
      updateGpuMutualExclusionUI(false);
      updateModelOptionsAvailability(false, state.isGeminiOnline, state.isOllamaOnline);
      return false;
    } catch (e) {
      kaggleFailCount += 1;
      if (state.isKaggleOnline && kaggleFailCount < 3) {
        return true;
      }
      state.isKaggleOnline = false;
      isGpuMaxActive = false;
      if (kaggleStatusBadge) {
        kaggleStatusBadge.textContent = "Offline";
        kaggleStatusBadge.className = "kaggle-status-badge";
      }
      updateGpuMutualExclusionUI(false);
      updateModelOptionsAvailability(false, state.isGeminiOnline, state.isOllamaOnline);
      return false;
    }
  }

  if (saveKaggleBtn && kaggleUrlInput) {
    saveKaggleBtn.addEventListener("click", async () => {
      const url = kaggleUrlInput.value.trim();
      if (!url) {
        showToast("Vui lòng nhập link Cloudflare hoặc Ngrok (ví dụ: https://xxxx.trycloudflare.com)", "warn", 3200);
        return;
      }

      saveKaggleBtn.textContent = "...";
      saveKaggleBtn.disabled = true;

      try {
        const res = await fetch("/api/config/remote-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ remote_url: url }),
        });

        const data = await res.json();
        const isOnline = Boolean(data.is_online);
        
        await fetch("/api/config/mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: isOnline ? "kaggle_gpu" : "local_api" }),
        });

        updateModelOptionsAvailability(isOnline, true);

        if (isOnline) {
          if (kaggleStatusBadge) {
            kaggleStatusBadge.textContent = "Online";
            kaggleStatusBadge.className = "kaggle-status-badge online";
          }
          const preferred = localStorage.getItem("rag_preferred_mode");
          const defaultOnlineMode = isGpuMaxActive
            ? "gpu_max"
            : (preferred === "hybrid" ? "hybrid" : "gpu_finetune");
          await setAllAgentsMode(defaultOnlineMode);
          showToast("Kết nối Kaggle Dual T4 thành công! " + (data.details || "2x GPU sẵn sàng."), "success", 3500);
        } else {
          if (kaggleStatusBadge) {
            kaggleStatusBadge.textContent = "Offline";
            kaggleStatusBadge.className = "kaggle-status-badge";
          }
          syncModelLabelsFromDropdowns();
          showToast("Chưa thể kết nối đến Kaggle: " + (data.details || "Worker chưa phản hồi. Đợi mô hình nạp xong rồi bấm Lưu lại."), "warn", 4500);
        }
        saveKaggleBtn.textContent = "Đã lưu";

        setTimeout(() => {
          saveKaggleBtn.textContent = "Lưu";
          saveKaggleBtn.disabled = false;
        }, 1800);
      } catch (err) {
        console.error("Save Kaggle URL Error:", err);
        showToast("Lỗi khi lưu URL: " + err.message, "error", 3600);
        saveKaggleBtn.textContent = "Lưu";
        saveKaggleBtn.disabled = false;
      }
    });
  }

  
  // Autonomous Reflection Loops Control
  const loopBtns = document.querySelectorAll(".loop-select-btn");
  const loopsStatusVal = document.getElementById("reflectionLoopsStatus");
  if (loopBtns.length > 0) {
    const curLoops = state.maxReflectionLoops || 2;
    loopBtns.forEach(btn => {
      btn.classList.toggle("active", parseInt(btn.dataset.loops, 10) === curLoops);
      btn.addEventListener("click", () => {
        const loops = parseInt(btn.dataset.loops, 10) || 2;
        state.maxReflectionLoops = loops;
        localStorage.setItem("researchdesk_loops", loops);
        loopBtns.forEach(b => b.classList.toggle("active", b === btn));
        if (loopsStatusVal) {
          const labels = { 1: "1 Vòng (Nhanh)", 2: "2 Vòng (Khuyên dùng)", 3: "3 Vòng (Chuyên sâu)" };
          loopsStatusVal.textContent = labels[loops] || `${loops} Vòng`;
        }
      });
    });
    if (loopsStatusVal) {
      const labels = { 1: "1 Vòng (Nhanh)", 2: "2 Vòng (Khuyên dùng)", 3: "3 Vòng (Chuyên sâu)" };
      loopsStatusVal.textContent = labels[curLoops] || `${curLoops} Vòng`;
    }
  }

  // Tự động phân tích và chọn mô hình tối ưu nhất cho 5 Agent
  if (autoSelectBestBtn) {
    autoSelectBestBtn.addEventListener("click", async () => {
      const origHtml = autoSelectBestBtn.innerHTML;
      autoSelectBestBtn.innerHTML = `
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg>
        <span>Đang tối ưu...</span>
      `;
      autoSelectBestBtn.disabled = true;

      try {
        // Trên Modal Cloud Server: Cấu hình tối ưu nhất luôn là Hybrid (Modal GPU L4 + Gemini API)
        if (state.cloudServerMode) {
          await setAllAgentsMode("hybrid");
          if (!state.publicDemoMode || state.adminAccess) {
            try {
              await fetch("/api/config/agents/auto-select", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({}),
              });
            } catch (_) {}
          }
          autoSelectBestBtn.innerHTML = `
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
            <span>Đã tối ưu!</span>
          `;
          showToast(
            "Đã áp dụng cấu hình tối ưu nhất: Hybrid (Modal GPU L4: Qwen3-8B · Reranker-4B LoRA · XLM-R NLI · Qwen3-32B + Gemini API).",
            "success",
            3600
          );
          return;
        }

        const res = await fetch("/api/config/agents/auto-select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        });
        const data = await res.json();

        if (data.status === "success" && data.agent_modes) {
          // Cập nhật lại giá trị trên từng dropdown
          document.querySelectorAll(".agent-model-select").forEach(select => {
            const agentKey = select.dataset.agent;
            let targetMode = data.agent_modes[agentKey];
            if (targetMode === "cpu") targetMode = "cpu_min";
            if (targetMode === "model" || targetMode === "kaggle" || targetMode === "kaggle_max") targetMode = "gpu_max";
            if (targetMode === "kaggle_fn" || targetMode === "fn" || targetMode === "gpu_ft") targetMode = "gpu_finetune";
            if (targetMode === "api") targetMode = "gemini";
            if (targetMode) {
              const opt = Array.from(select.options).find(o => o.value === targetMode);
              if (opt && !opt.disabled) {
                select.value = targetMode;
              }
            }
          });

          syncModelLabelsFromDropdowns();
          try {
            if (isCustomAgentMix()) {
              localStorage.setItem("rag_custom_agent_modes", JSON.stringify(getSelectedAgentModes()));
            } else {
              localStorage.removeItem("rag_custom_agent_modes");
              localStorage.setItem("rag_preferred_mode", getCurrentSelectedMode());
            }
          } catch (_) {}

          autoSelectBestBtn.innerHTML = `
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
            <span>Đã tối ưu!</span>
          `;
        }
      } catch (err) {
        console.warn("Auto-select error:", err);
      } finally {
        setTimeout(() => {
          autoSelectBestBtn.innerHTML = origHtml;
          autoSelectBestBtn.disabled = false;
        }, 1600);
      }
    });
  }

  async function setAllAgentsMode(mode) {
    let canonMode = mode;
    if (canonMode === "kaggle_fn" || canonMode === "fn" || canonMode === "gpu_ft" || canonMode === "ft") canonMode = "gpu_finetune";
    if (state.cloudServerMode) {
      canonMode = sanitizeCloudMode(canonMode);
    }
    try {
      localStorage.setItem("rag_preferred_mode", canonMode);
      localStorage.removeItem("rag_custom_agent_modes");
    } catch (_) {}
    const agentModes = {};
    document.querySelectorAll(".agent-model-select").forEach(select => {
      const agentKey = select.dataset.agent;
      select.value = canonMode;
      if (!select.value) {
        const matchingOpt = Array.from(select.options).find(o => o.value === canonMode);
        if (matchingOpt) select.value = matchingOpt.value;
      }
      if (!select.value) {
        select.value = state.cloudServerMode ? "hybrid" : "cpu_min";
      }
      agentModes[agentKey] = select.value;
    });

    syncModelLabelsFromDropdowns();
    updateGeminiUsageBadge();

    if (state.publicDemoMode && !state.adminAccess) {
      return;
    }

    try {
      await fetch("/api/config/agents", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ agent_modes: agentModes }),
      });
    } catch (e) {
      console.warn("Failed to persist agent modes:", e);
    }
  }

  // ==================== HOT-SWAP GPU VRAM MUTUAL EXCLUSION ====================
  let isGpuMaxActive = false;

  function updateGpuMutualExclusionUI(is32b) {
    isGpuMaxActive = Boolean(is32b);
    const hotSwapBanner = document.getElementById("hotSwapBanner");
    const gpuFnBtn = document.querySelector('.quick-select-btn[data-mode="gpu_finetune"]');

    if (isGpuMaxActive) {
      if (hotSwapBanner) hotSwapBanner.classList.add("show");
      if (gpuFnBtn) {
        gpuFnBtn.classList.add("vram-locked-dimmed");
        gpuFnBtn.title = "⚠️ Đang khóa: Toàn bộ 32GB VRAM đang được GPU Max 32B độc chiếm.";
      }
      document.querySelectorAll(".agent-model-select").forEach(sel => {
        Array.from(sel.options).forEach(opt => {
          if (opt.value === "gpu_finetune") {
            opt.disabled = true;
          }
        });
      });
    } else {
      if (hotSwapBanner) hotSwapBanner.classList.remove("show");
      if (gpuFnBtn) {
        gpuFnBtn.classList.remove("vram-locked-dimmed");
        gpuFnBtn.title = "Áp dụng GPU Finetune (Cụm 7 Mô Hình SOTA) cho toàn bộ 5 Agent";
      }
      document.querySelectorAll(".agent-model-select").forEach(sel => {
        Array.from(sel.options).forEach(opt => {
          if (opt.value === "gpu_finetune") {
            opt.disabled = false;
          }
        });
      });
    }
  }

  function showHotSwapModalDialog(targetMode) {
    const isTo32B = (targetMode === "gpu_max");
    const targetTitle = isTo32B ? "GPU Max (Đại mô hình Qwen-32B AWQ)" : "Cụm 7 Mô Hình SOTA Finetune";
    const estimatedSeconds = isTo32B ? 85 : 40;

    const existing = document.getElementById("hotSwapModalOverlay");
    if (existing) existing.remove();

    const overlay = document.createElement("div");
    overlay.id = "hotSwapModalOverlay";
    overlay.className = "hot-swap-overlay";
    overlay.innerHTML = `
      <div class="hot-swap-card">
        <div class="hot-swap-header">
          <div class="hot-swap-icon-badge">⚡</div>
          <div class="hot-swap-title">Tiến hành Hoán đổi VRAM</div>
        </div>
        <div class="hot-swap-desc" id="hotSwapDescText">
          Để kích hoạt <strong>${targetTitle}</strong>, hệ thống cần tiến hành hoán đổi VRAM trên cụm Dual Tesla T4 (khoảng ${estimatedSeconds}s).
          <br><br>
          Bạn có muốn tiến hành hoán đổi VRAM ngay bây giờ không?
        </div>
        
        <div class="hot-swap-actions" id="hotSwapActionBtns">
          <button class="hot-swap-btn btn-cancel" id="hotSwapCancelBtn">Huỷ</button>
          <button class="hot-swap-btn btn-ok" id="hotSwapConfirmBtn">OK</button>
        </div>

        <div class="hot-swap-progress-section" id="hotSwapProgressSection" style="display: none;">
          <div class="hot-swap-progress-bar-bg">
            <div class="hot-swap-progress-bar-fill" id="hotSwapProgressBar"></div>
          </div>
          <div class="hot-swap-status-text">
            <span class="hot-swap-pulse-dot" id="hotSwapPulseDot"></span>
            <span id="hotSwapStatusLabel">Đang tải tài nguyên...</span>
            <span class="hot-swap-countdown-badge" id="hotSwapCountdown">${estimatedSeconds}s</span>
          </div>
          <div style="margin-top: 6px; display: flex; justify-content: center;">
            <button class="hot-swap-btn btn-cancel" id="hotSwapAbortBtn" style="font-size: 12px; padding: 4px 14px;">Đóng</button>
          </div>
        </div>
      </div>
    `;
    document.body.appendChild(overlay);

    const cancelBtn = document.getElementById("hotSwapCancelBtn");
    const confirmBtn = document.getElementById("hotSwapConfirmBtn");
    const abortBtn = document.getElementById("hotSwapAbortBtn");
    const descText = document.getElementById("hotSwapDescText");
    const actionsGroup = document.getElementById("hotSwapActionBtns");
    const progressSection = document.getElementById("hotSwapProgressSection");
    const progressBar = document.getElementById("hotSwapProgressBar");
    const statusLabel = document.getElementById("hotSwapStatusLabel");
    const countdownBadge = document.getElementById("hotSwapCountdown");

    let isClosed = false;
    let pollTimer = null;
    let progressTimer = null;

    function cleanup() {
      isClosed = true;
      if (progressTimer) clearInterval(progressTimer);
      if (pollTimer) clearInterval(pollTimer);
      overlay.remove();
    }

    cancelBtn.addEventListener("click", cleanup);
    if (abortBtn) abortBtn.addEventListener("click", cleanup);

    confirmBtn.addEventListener("click", async () => {
      // 1. Chuyển đổi giao diện sang thanh tiến trình trắng đen
      actionsGroup.style.display = "none";
      progressSection.style.display = "flex";
      descText.innerHTML = `Hệ thống đang điều phối hoán đổi VRAM trên cụm Dual Tesla T4 để kích hoạt <strong>${targetTitle}</strong>. Quá trình nạp trọng số diễn ra tự động...`;

      let progress = 0;
      let remaining = estimatedSeconds;
      progressTimer = setInterval(() => {
        progress += (100 / (estimatedSeconds * 10));
        if (progress > 94) progress = 94;
        if (progressBar) progressBar.style.width = progress + "%";
        remaining -= 0.1;
        if (countdownBadge) {
          if (remaining > 0) {
            countdownBadge.textContent = Math.ceil(remaining) + "s";
          } else {
            countdownBadge.textContent = Math.abs(Math.floor(remaining)) + "s+";
            if (statusLabel && (statusLabel.textContent === "Đang tải tài nguyên..." || statusLabel.textContent.includes("tải"))) {
              statusLabel.textContent = "Đang khởi tạo engine inference...";
            }
          }
        }
      }, 100);

      // 2. Thăm dò real-time trạng thái supervisor
      pollTimer = setInterval(async () => {
        if (isClosed) return;
        try {
          const res = await fetch("/api/remote/gpu-status");
          if (!res.ok) return;
          const statusData = await res.json();
          if (statusData.switch_message) {
            statusLabel.textContent = statusData.switch_message;
          }
          const isTargetActive = (statusData.active_mode === targetMode);
          const isNotSwitching = !statusData.is_switching;
          const isWorkerHealthy = statusData.worker_health && (statusData.worker_health.worker_status === "online" || !statusData.worker_health.error);
          if (isTargetActive && (isNotSwitching || isWorkerHealthy)) {
            completeSuccess();
          }
        } catch (_) {}
      }, 2000);

      async function completeSuccess() {
        if (isClosed) return;
        clearInterval(progressTimer);
        clearInterval(pollTimer);
        if (progressBar) progressBar.style.width = "100%";
        if (statusLabel) statusLabel.textContent = "Hoàn tất nạp mô hình!";
        if (countdownBadge) countdownBadge.textContent = "Xong";

        setTimeout(async () => {
          cleanup();
          isGpuMaxActive = isTo32B;
          await setAllAgentsMode(targetMode);
          updateGpuMutualExclusionUI(isTo32B);
        }, 400);
      }

      // 3. Gửi lệnh hoán đổi
      try {
        const res = await fetch("/api/remote/switch-mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target_mode: targetMode })
        });
        const data = await res.json();

        if (isClosed) return;

        if (!res.ok) {
          clearInterval(progressTimer);
          clearInterval(pollTimer);
          if (progressBar) progressBar.style.backgroundColor = "#ef4444";
          if (statusLabel) statusLabel.textContent = "Lỗi: " + (data.detail || res.statusText);
          if (countdownBadge) countdownBadge.style.display = "none";
          descText.innerHTML = `<span style="color:#b91c1c; font-weight:500;">Không thể hoàn tất hoán đổi VRAM: ${data.detail || "Worker gặp lỗi trên Kaggle."}</span>`;
          return;
        }

        completeSuccess();
      } catch (err) {
        if (isClosed) return;
        clearInterval(progressTimer);
        clearInterval(pollTimer);
        if (progressBar) progressBar.style.backgroundColor = "#ef4444";
        if (statusLabel) statusLabel.textContent = "Không thể kết nối đến Kaggle: " + err.message;
        descText.innerHTML = `<span style="color:#b91c1c; font-weight:500;">Mất kết nối tới máy chủ Kaggle: ${err.message}.</span>`;
      }
    });
  }

  // Hook revert button
  const revertTo7ModelsBtn = document.getElementById("revertTo7ModelsBtn");
  if (revertTo7ModelsBtn) {
    revertTo7ModelsBtn.addEventListener("click", () => {
      showHotSwapModalDialog("gpu_finetune");
    });
  }

  quickSelectBtns.forEach(btn => {
    btn.addEventListener("click", async () => {
      const mode = btn.dataset.mode;
      if (btn.classList.contains("mode-offline-dimmed") || (btn.parentElement && btn.parentElement.classList.contains("mode-offline-dimmed"))) {
        if (mode === "cpu_max") {
          showToast("Máy chủ Ollama (CPU Max) đang tắt. Hãy bấm nút [OFF] ngay bên cạnh để bật.", "warn", 3500);
        } else if (mode.startsWith("gpu")) {
          showToast("Cụm Kaggle GPU chưa kết nối. Hãy dán link Tunnel bên dưới và bấm Lưu.", "warn", 3500);
        }
        return;
      }
      if (btn.classList.contains("vram-locked-dimmed")) {
        showToast("GPU Max 32B đang độc chiếm VRAM. Hãy bấm 'Đổi về 7 Mô Hình' trước.", "warn", 3500);
        return;
      }
      if (mode === "gpu_max" && !isGpuMaxActive) {
        showHotSwapModalDialog("gpu_max");
        return;
      }
      setAllAgentsMode(mode);
      if (mode !== "gpu_max") {
        updateGpuMutualExclusionUI(false);
      }
    });
  });

  agentModelSelects.forEach(select => {
    select.addEventListener("change", async () => {
      const agent = select.dataset.agent;
      const mode = select.value;

      syncModelLabelsFromDropdowns();
      try {
        if (isCustomAgentMix()) {
          localStorage.setItem("rag_custom_agent_modes", JSON.stringify(getSelectedAgentModes()));
        } else {
          localStorage.removeItem("rag_custom_agent_modes");
          localStorage.setItem("rag_preferred_mode", mode);
        }
      } catch (_) {}

      if (state.publicDemoMode && !state.adminAccess) {
        return;
      }

      try {
        await fetch("/api/config/agents", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ agent, mode }),
        });
      } catch (e) {
        console.warn("Failed to update agent mode:", e);
      }
    });
  });

  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function readCitationReferences(data, evidence, figures = []) {
    const source = data?.result?.citation_references ?? data?.citation_references;
    const citations = new Map();
    if (!source || typeof source !== "object") return citations;

    const documentsById = new Map(state.documents.map(doc => [doc.id, doc]));
    const listFormat = Array.isArray(source);
    for (const [key, ref] of Object.entries(source)) {
      const refId = Number(ref?.ref_id ?? (listFormat ? undefined : key));
      const documentId = ref?.document_id;
      const page = Number(ref?.page);
      if (!Number.isSafeInteger(refId) || refId < 1 || !Number.isSafeInteger(page) || page < 1 ||
          typeof documentId !== "string" || !documentId.trim()) continue;
      if (citations.has(refId)) {
        citations.set(refId, null);
        continue;
      }

      const matches = evidence.filter(s => ref.evidence_id && (s?.id || s?.evidence_id) === ref.evidence_id &&
        (s.catalog_id || s.document_id || s.doc_id) === documentId && Number(s.page ?? s.page_no) === page &&
        (!s.document_sha256 || !ref.document_sha256 || s.document_sha256 === ref.document_sha256) &&
        (!s.occurrence_id || !ref.occurrence_id || s.occurrence_id === ref.occurrence_id));
      const span = matches.length === 1 ? matches[0] : null;
      const doc = documentsById.get(documentId);
      const name = doc?.name || doc?.title || ref.filename || documentId;
      const target = { ...span, ...ref };
      const regions = pdfRegionsForEvidence(target, page);
      const figureBox = matchFigureForEvidence(target, figures);
      citations.set(refId, {
        documentId,
        page,
        name,
        quote: ref.quote || span?.quote || span?.text || "",
        evidence_id: ref.evidence_id,
        source_unit_id: target.source_unit_id,
        occurrence_id: target.occurrence_id,
        sha256: target.document_sha256,
        regions,
        figureBox,
      });
    }
    return citations;
  }

  function isSingleDocumentMode(data, citations, evidence = []) {
    const docIds = new Set();
    if (Array.isArray(data?.document_ids)) {
      data.document_ids.filter(Boolean).forEach(id => docIds.add(String(id)));
    }
    if (Array.isArray(data?.documents)) {
      data.documents.forEach(d => {
        const id = d && (d.id || d.document_id);
        if (id) docIds.add(String(id));
      });
    }
    if (citations && typeof citations.values === "function") {
      for (const c of citations.values()) {
        if (c && c.documentId) docIds.add(String(c.documentId));
      }
    }
    if (Array.isArray(evidence)) {
      for (const ev of evidence) {
        const id = ev && (ev.document_id || ev.doc_id);
        if (id) docIds.add(String(id));
      }
    }
    if (docIds.size > 1) return false;
    if (docIds.size === 1) return true;
    return state.checkedDocIds.size <= 1;
  }

  function stripSingleDocFilenameCitations(text) {
    if (!text) return "";
    return String(text).replace(
      /(?:`[^`\n]+?\.pdf`|\b[\w./-]+\.pdf)\s*\(\s*(trang|page)\s*(\d+)\s*\)/gi,
      (_m, label, pageNum) => `${label.toLowerCase() === "page" ? "Page" : "Trang"} ${pageNum}`
    );
  }

  function renderCitationButton({ documentId, page, name, quote, regions, figureBox, sha256 }, marker = "", options = {}) {
    const singleDoc = Boolean(options && options.singleDoc);
    const shortName = name.length > 20 ? name.slice(0, 18) + "..." : name;
    const regionsAttr = Array.isArray(regions) && regions.length
      ? ` data-regions="${escapeHtml(JSON.stringify(regions))}"`
      : "";
    const figAttr = figureBox
      ? ` data-figure-box="${escapeHtml(JSON.stringify(figureBox))}"`
      : "";
    const badgeLabel = singleDoc
      ? `Trang ${page}`
      : `${marker}${escapeHtml(shortName)} • Trang ${page}`;
    return `<button type="button" class="inline-citation-badge" data-doc="${escapeHtml(documentId)}" data-sha256="${escapeHtml(sha256 || "")}" data-page="${page}" data-quote="${escapeHtml(quote)}"${regionsAttr}${figAttr} title="Mở ${escapeHtml(name)} tại trang ${page}">${badgeLabel}</button>`;
  }

  function renderUnverifiedCitation(marker) {
    return `<span title="Trích dẫn chưa xác minh">${marker}</span>`;
  }

  // Shared Unicode-to-LaTeX math normalizer for KaTeX (chat + sidecar)
  function normalizeUnicodeMathForKatex(input) {
    let out = (input || "")
      .replace(/−/g, "-")
      .replace(/×/g, " \\times ")
      .replace(/⋅/g, " \\cdot ")
      .replace(/≤/g, " \\le ")
      .replace(/≥/g, " \\ge ")
      .replace(/≠/g, " \\ne ")
      .replace(/≈/g, " \\approx ")
      .replace(/∈/g, " \\in ")
      .replace(/∑/g, " \\sum ")
      .replace(/∏/g, " \\prod ")
      .replace(/∫/g, " \\int ")
      .replace(/√\s*\(([^)]+)\)/g, "\\sqrt{$1}")
      .replace(/√\s*([A-Za-z0-9_]+)/g, "\\sqrt{$1}")
      .replace(/²/g, "^{2}")
      .replace(/³/g, "^{3}")
      .replace(/₁/g, "_{1}")
      .replace(/₂/g, "_{2}");
    // Auto-align \begin{aligned}...\end{aligned} blocks lacking `&` markers so KaTeX aligns cleanly
    // along relation operators (`\leftarrow`, `=`, etc.) instead of shoving every row flush-right.
    out = out.replace(/\\begin\{aligned\}([\s\S]*?)\\end\{aligned\}/g, (match, body) => {
      if (body.includes("&") || !body.includes("\\\\")) return match;
      const rows = body.split("\\\\");
      const alignedRows = rows.map(row => {
        const trimmed = row.trim();
        if (!trimmed) return row;
        const relMatch = trimmed.match(/(\\leftarrow|\\rightarrow|\\leftrightarrow|\\approx|\\equiv|\\propto|\\le(?:q)?|\\ge(?:q)?|\\neq|=)/);
        if (relMatch) {
          const idx = trimmed.indexOf(relMatch[0]);
          return `${trimmed.slice(0, idx)}&${trimmed.slice(idx)}`;
        }
        return `&${trimmed}`;
      });
      return `\\begin{aligned}${alignedRows.join(" \\\\ ")}\\end{aligned}`;
    });
    return out;
  }

  // Enhanced Markdown Renderer with Code Blocks, Lists, Tables, Semantic Badges & KaTeX
  function renderMarkdown(md, citations, options = {}) {
    if (!md) return "";
    const singleDoc = Boolean(options && options.singleDoc);
    // Strip internal HTML splitter comments so they NEVER leak into visible UI
    let text = String(md).replace(/<!--[\s\S]*?-->/g, "").trim();

    // 1. Pre-process code blocks and mathematical formula blocks ($$...$$, \[...\], $...$, \(...\))
    const codeBlocks = [];
    text = text.replace(/```([a-z0-9_-]*)\n([\s\S]*?)```/gim, (match, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre class="code-block"><code class="language-${lang}">${escapeHtml(code.trim())}</code></pre>`);
      return `@@CODEBLOCK${idx}@@`;
    });

    // 1b. Self-healing LaTeX recovery for historical saved runs & LLM mixed-dollar outputs
    //     (heals split exponents `$\epsilon = 10$^{-8}` and bare/fragmented equations `m_t \leftarrow $\beta_1$ \cdot m_{t-1}`)
    const repairBrokenAndBareLatex = (rawMd) => {
      if (!rawMd || (!rawMd.includes("\\") && !rawMd.includes("$"))) return rawMd;
      const inlineCodes = [];
      let work = rawMd.replace(/`[^`\n]+`/g, (m) => {
        const idx = inlineCodes.length;
        inlineCodes.push(m);
        return `@@INLINECODE${idx}@@`;
      });

      // Step A: Re-attach split scientific exponents / subscripts dangling immediately after a closing `$`
      work = work.replace(
        /(\$[^$\n]+?)\$(\s*(?:\^\s*(?:\{[^{}]+\}|[+-]?[A-Za-z0-9]+)|_\s*(?:\{[^{}]+\}|[A-Za-z0-9]+))+)/g,
        "$1$2$"
      );

      const _BARE_CMD_RE = /\\(?:leftarrow|rightarrow|gets|mapsto|cdot|times|widehat|widetilde|hat|tilde|sqrt|frac|dfrac|nabla|partial|sum|prod|alpha|beta|gamma|delta|epsilon|varepsilon|theta|vartheta|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|varphi|psi|omega|approx|propto|le|ge|leq|geq|neq|in)\b/;
      const _BARE_REL_RE = /(?::=|\\leftarrow|\\gets|\\rightarrow|\\mapsto|\\approx|\\propto|(?<![<>!=])=(?!=))/;
      const _VI_PROSE_RE = /[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]/i;
      const _PROSE_STOP_WORDS = new Set(["is", "are", "was", "of", "in", "to", "at", "by", "as", "or", "on", "for", "and", "the", "with", "la", "va", "co", "gom", "cua", "cho", "voi", "trong"]);

      const lines = work.split(/\r?\n/);
      let inDisplay = false;
      const repaired = lines.map((ln) => {
        const trimmed = ln.trim();
        if (trimmed === "$$") {
          inDisplay = !inDisplay;
          return ln;
        }
        if (inDisplay || trimmed.startsWith("#") || trimmed.startsWith("|") || trimmed.startsWith(">") || ln.includes("$$")) {
          return ln;
        }
        const outsideDollar = ln.replace(/(?<!\\)\$[^$\n]+?(?<!\\)\$/g, " ");
        if (!_BARE_CMD_RE.test(outsideDollar)) return ln;

        let cur = ln;
        // Step B: If a bare math equation with a relation (`\leftarrow`, `=`) exists outside `$...$`,
        // merge fragmented inline `$...$` pieces inside that equation and wrap the complete equation cleanly.
        if (_BARE_REL_RE.test(outsideDollar)) {
          const merged = cur.replace(/(?<!\\)\$([^$\n]{1,40}?)(?<!\\)\$/g, (m, inner) =>
            _VI_PROSE_RE.test(inner) ? m : inner
          );
          const relM = merged.match(_BARE_REL_RE);
          if (relM) {
            const relPos = relM.index;
            const relEnd = relPos + relM[0].length;
            // Scan left from relPos over balanced brackets, \commands, subscripted tokens, and short math variables
            let eqStart = relPos;
            let i = relPos - 1;
            let pd = 0, bd = 0, kd = 0;
            while (i >= 0) {
              const ch = merged[i];
              if (ch === "$" || ch === ":") break;
              if (ch === ")") { pd++; eqStart = i; i--; continue; }
              if (ch === "(") { if (pd > 0) { pd--; eqStart = i; i--; continue; } break; }
              if (ch === "}") { bd++; eqStart = i; i--; continue; }
              if (ch === "{") { if (bd > 0) { bd--; eqStart = i; i--; continue; } break; }
              if (ch === "]") { kd++; eqStart = i; i--; continue; }
              if (ch === "[") { if (kd > 0) { kd--; eqStart = i; i--; continue; } break; }
              if (pd > 0 || bd > 0 || kd > 0) { eqStart = i; i--; continue; }
              if (ch === " " || ch === "\t") {
                let j = i;
                while (j >= 0 && (merged[j] === " " || merged[j] === "\t")) j--;
                if (j < 0) break;
                const pCh = merged[j];
                if ("})]^_+-*/|".includes(pCh)) { eqStart = j; i = j; continue; }
                let k = j;
                while (k >= 0 && /[A-Za-z0-9_^\\]/.test(merged[k])) k--;
                const tok = merged.slice(k + 1, j + 1);
                const prevCharBeforeTok = k >= 0 ? merged[k] : "";
                if (
                  tok &&
                  !_VI_PROSE_RE.test(prevCharBeforeTok) &&
                  (tok.startsWith("\\") || tok.includes("_") || tok.includes("^") || (tok.length <= 2 && !_PROSE_STOP_WORDS.has(tok.toLowerCase())))
                ) {
                  eqStart = k + 1;
                  i = k;
                  continue;
                }
                break;
              }
              if ("_^+-*/|,.'\\".includes(ch)) { eqStart = i; i--; continue; }
              if (/[A-Za-z0-9]/.test(ch)) {
                let k = i;
                while (k >= 0 && /[A-Za-z0-9_^\\]/.test(merged[k])) k--;
                const tok = merged.slice(k + 1, i + 1);
                if (tok.startsWith("\\") || tok.includes("_") || tok.includes("^") || tok.length <= 2) {
                  eqStart = k + 1;
                  i = k;
                  continue;
                }
                break;
              }
              break;
            }
            // Scan right from relEnd respecting `{...}` brace depth, stopping before `[1]`, sentence `.`, or Vietnamese prose
            let braceF = 0;
            let idxF = relEnd;
            while (idxF < merged.length) {
              const chF = merged[idxF];
              if (chF === "{") { braceF++; idxF++; continue; }
              if (chF === "}") { if (braceF > 0) braceF--; idxF++; continue; }
              if (braceF === 0) {
                if (chF === "$") break;
                if (/^\s*\[\d+\]/.test(merged.slice(idxF))) break;
                if (/^\.\s*(?:\[\d+\]|[A-ZÀ-Ỹ]|$)/.test(merged.slice(idxF))) break;
                const viM = merged.slice(idxF).match(/^\s+([A-Za-zÀ-Ỹà-ỹ]+)/);
                if (viM && _VI_PROSE_RE.test(viM[1])) break;
              }
              idxF++;
            }
            const eqCandidate = merged.slice(eqStart, idxF).trim().replace(/\.$/, "");
            if (eqCandidate.length >= 4 && _BARE_CMD_RE.test(eqCandidate) && !eqCandidate.includes("$")) {
              const prefix = merged.slice(0, eqStart);
              const suffix = merged.slice(idxF);
              cur = `${prefix}$${eqCandidate}$${suffix}`;
            }
          }
        }

        // Step C: Wrap any remaining stray bare LaTeX symbols outside `$...$`
        const parts = cur.split(/((?<!\\)\$[^$\n]+?(?<!\\)\$)/);
        return parts.map((p) => {
          if (p.startsWith("$") && p.endsWith("$")) return p;
          return p.replace(
            /(\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|theta|vartheta|lambda|mu|nu|xi|pi|rho|sigma|Sigma|tau|phi|varphi|psi|omega|Omega|Delta|Gamma|Lambda|Phi|Psi|Theta|tilde|hat|widehat|widetilde|bar|overline|mathbf|boldsymbol|mathcal|mathbb|sqrt|nabla|partial|leftarrow|gets|rightarrow|mapsto|cdot|times)(?:\{[^{}]+\})*(?:[_^](?:\{[^{}]+\}|\\[a-zA-Z]+|[A-Za-z0-9]+))*)/g,
            "$$$1$$".replace(/\$\$/g, "$")
          );
        }).join("");
      });

      work = repaired.join("\n");
      inlineCodes.forEach((ic, idx) => {
        work = work.replace(`@@INLINECODE${idx}@@`, () => ic);
      });
      return work;
    };
    text = repairBrokenAndBareLatex(text);

    const mathBlocks = [];
    const stashMath = (rawExpr, displayMode) => {
      const idx = mathBlocks.length;
      const expr = (rawExpr || "").trim();
      const katexExpr = normalizeUnicodeMathForKatex(expr);
      let rendered = "";
      if (typeof window !== "undefined" && window.katex && typeof window.katex.renderToString === "function") {
        try {
          rendered = window.katex.renderToString(katexExpr, { displayMode, throwOnError: false });
          rendered = displayMode
            ? `<div class="math-block katex-block-wrap">${rendered}</div>`
            : `<span class="math-inline">${rendered}</span>`;
        } catch (_err) {
          rendered = "";
        }
      }
      if (!rendered) {
        rendered = displayMode
          ? `<div class="math-block">${escapeHtml(expr)}</div>`
          : `<code class="mono-code math-inline">${escapeHtml(expr)}</code>`;
      }
      const token = displayMode ? `@@MATHBLOCKD${idx}@@` : `@@MATHBLOCKI${idx}@@`;
      mathBlocks.push({ token, html: rendered });
      return token;
    };
    text = text.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (m, d1, d2) => {
      if (d2 !== undefined) {
        const inner = d2.trim();
        // Never treat escaped citation brackets like \[149\] or \[2, 3\] as LaTeX display math!
        if (/^[uU]?\d+(?:\s*[,–-]\s*[uU]?\d+)*$/.test(inner)) {
          return `\\[${inner}]`;
        }
        // Reject accidental capture between two separate escaped citations across prose
        if (inner.length > 180 && !/[\\=^_{}+<>∑∏∫√]/.test(inner)) {
          return m;
        }
      }
      return stashMath(d1 || d2, true);
    });
    text = text.replace(/(?<!\\)\$([^\$\n]+?)\$|\\\(([\s\S]+?)\\\)/g, (_m, i1, i2) => stashMath(i1 || i2, false));
    // Convert stray bare LaTeX comparison/operator macros outside math delimiters (`(\ge 11)` -> `(≥ 11)`)
    text = text
      .replace(/\\(?:geq|ge)\b/g, "≥")
      .replace(/\\(?:leq|le)\b/g, "≤")
      .replace(/\\(?:neq|ne)\b/g, "≠")
      .replace(/\\approx\b/g, "≈")
      .replace(/\\pm\b/g, "±");

    // 2. Escape HTML
    let html = escapeHtml(text);

    // Restore code blocks using callback so `$&` / `$$` inside code snippets are never mangled
    codeBlocks.forEach((cb, idx) => {
      html = html.replace(`@@CODEBLOCK${idx}@@`, () => cb);
    });

    // 3. Inline code & Semantic Status Pills
    html = html.replace(/`([^`]+)`/gim, '<code class="mono-code">$1</code>');
    html = html
      .replace(/(?:<code class="mono-code">)?\[SUPPORT\s*-\s*KHỚP\s*100%\](?:<\/code>)?/gi, '<span class="status-pill status-pill-ok">✓ Khớp 100%</span>')
      .replace(/(?:<code class="mono-code">)?\[SUPPORT\s*-\s*XÁC\s*MINH\](?:<\/code>)?/gi, '<span class="status-pill status-pill-ok">✓ Đã xác minh</span>')
      .replace(/(?:<code class="mono-code">)?\[PASS\s*-\s*VERIFIED\](?:<\/code>)?/gi, '<span class="status-pill status-pill-ok">✓ Pass</span>')
      .replace(/(?:<code class="mono-code">)?\[TRÍCH\s*DẪN\s*NGUYÊN\s*VĂN\](?:<\/code>)?/gi, '<span class="status-pill status-pill-info">Trích dẫn gốc</span>')
      .replace(/\[<code class="mono-code">(?:SUPPORTED|ANSWERED_DIRECT_QUOTE|ANSWERED)<\/code>\]/gi, '<span class="status-pill status-pill-ok">✓ Đã xác minh</span>')
      .replace(/\[<code class="mono-code">PARTIAL_EVIDENCE<\/code>\]/gi, '<span class="status-pill status-pill-partial">◐ Bằng chứng một phần</span>')
      .replace(/\[<code class="mono-code">CONTRADICTED<\/code>\]/gi, '<span class="status-pill status-pill-danger">✕ Mâu thuẫn nguồn</span>')
      .replace(/\[<code class="mono-code">VERIFICATION_FAILED<\/code>\]/gi, '<span class="status-pill status-pill-danger">⚠ Kiểm chứng thất bại</span>')
      .replace(/\[<code class="mono-code">(?:INSUFFICIENT_EVIDENCE|NOT_FOUND_IN_DOCUMENT)<\/code>\]/gi, '<span class="status-pill status-pill-warn">Chưa đủ bằng chứng</span>')
      .replace(/\[<code class="mono-code">CLARIFICATION_NEEDED<\/code>\]/gi, '<span class="status-pill status-pill-info">Cần làm rõ</span>');

    // 4. Headers (ensure newline separation even if glued to previous sentence, without splitting ##/###/####)
    html = html.replace(/([^\n#])\s*(#{1,4}\s+[^\n]+)/g, '$1\n\n$2\n');
    html = html.replace(/^#### (.*$)/gim, '<h4 class="chat-h4">$1</h4>');
    html = html.replace(/^### (.*$)/gim, '<h3 class="chat-h3">$1</h3>');
    html = html.replace(/^## (.*$)/gim, '<h2 class="chat-h2">$1</h2>');
    html = html.replace(/^# (.*$)/gim, '<h1 class="chat-h1">$1</h1>');

    // 5. Bold & Italic (line-scoped so asterisks in formulas or across lines never corrupt paragraphs)
    html = html.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/(?<!\*)\*([^*\n]+?)\*(?!\*)/g, '<em>$1</em>');

    // 5.5 Markdown Tables (with GFM column alignment & escaped-pipe tolerance)
    html = html.replace(/(?:^|\n)((?:\|[^\r\n]+\|\r?\n?)+)/g, (match, tableBlock) => {
      const rows = tableBlock.trim().split(/\r?\n/).map(r => r.trim()).filter(Boolean);
      if (rows.length < 2) return match;
      const splitCells = (row) => row.replace(/\\\|/g, "&#124;").split('|').slice(1, -1).map(c => c.trim());
      const hasSeparator = /^\|[\s|:\-]+\|$/.test(rows[1]);
      const aligns = hasSeparator
        ? splitCells(rows[1]).map(sep => {
            const left = sep.startsWith(':');
            const right = sep.endsWith(':');
            if (left && right) return 'center';
            if (right) return 'right';
            return 'left';
          })
        : [];
      const parseRow = (row, isHeader = false) => {
        const cells = splitCells(row);
        const tag = isHeader ? 'th' : 'td';
        return '<tr>' + cells.map((c, idx) => {
          const align = aligns[idx] ? ` style="text-align:${aligns[idx]}"` : '';
          return `<${tag}${align}>${c}</${tag}>`;
        }).join('') + '</tr>';
      };
      const thead = '<thead>' + parseRow(rows[0], true) + '</thead>';
      const dataRows = hasSeparator ? rows.slice(2) : rows.slice(1);
      const tbody = '<tbody>' + dataRows.map(r => parseRow(r, false)).join('') + '</tbody>';
      return `\n<div class="chat-table-wrapper"><table class="chat-table">${thead}${tbody}</table></div>\n`;
    });

    // 5.6 Ensure inline numbered items glued after ':' or ';' start on fresh lines without breaking 'Figure 3.' or 'Table 2.'
    // (NOTE: Do NOT split mid-line `- ` or `* ` — that destroys hyphenated prose, math `(1 - \beta_1)`, and status badges!)
    html = html.replace(/([:\;])[ \t]+([0-9]+\.\s+(?:\*\*|<strong>|[A-ZÀ-ỸĐ]))/gi, '$1\n\n$2');
    html = html.replace(/([\.\!\?])[ \t]+(•\s+)/g, '$1\n$2');

    // 6. Clean up extra whitespace before punctuation and tidy orphan leading comma after display-math blocks
    html = html.replace(/[ \t]+([,\.])/g, '$1');
    html = html.replace(/(@@MATHBLOCKD\d+@@)[ \t]*\n*[,;][ \t]+([a-zà-ỹ])/g, (_m, tok, ch) => `${tok}\n\n${ch.toUpperCase()}`);

    // 7. Structured List Parsing with Lookahead & Tag Symmetry
    const lines = html.split(/\r?\n/);
    const processedLines = [];
    let currentListType = null; // null | 'ul' | 'ol'

    function closeCurrentList() {
      if (currentListType === 'ul') {
        processedLines.push('</ul>');
      } else if (currentListType === 'ol') {
        processedLines.push('</ol>');
      }
      currentListType = null;
    }

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();

      // Blank line handling: Check lookahead to prevent breaking loose lists
      if (trimmed.length === 0) {
        let nextListType = null;
        for (let j = i + 1; j < lines.length; j++) {
          const nextTrimmed = lines[j].trim();
          if (nextTrimmed.length === 0) continue;
          if (nextTrimmed.match(/^(\s*)[-\*•]\s+/)) {
            nextListType = 'ul';
          } else if (nextTrimmed.match(/^(\s*)\d+\.\s+/)) {
            nextListType = 'ol';
          }
          break;
        }

        if (currentListType && nextListType === currentListType) {
          // Keep current list open across blank line between items
          continue;
        } else {
          closeCurrentList();
          continue;
        }
      }

      if (/^[-*_]{3,}$/.test(trimmed)) {
        closeCurrentList();
        processedLines.push('<hr class="chat-hr">');
        continue;
      }

      const ulMatch = line.match(/^(\s*)[-\*•]\s+(.*)$/);
      const olMatch = line.match(/^(\s*)(\d+)\.\s+(.*)$/);

      if (ulMatch) {
        if (currentListType !== 'ul') {
          closeCurrentList();
          processedLines.push('<ul class="chat-bullet-list">');
          currentListType = 'ul';
        }
        const isSub = ulMatch[1].length >= 2;
        const subClass = isSub ? ' class="chat-sub-bullet"' : '';
        processedLines.push(`<li${subClass}>${ulMatch[2]}</li>`);
      } else if (olMatch) {
        if (currentListType !== 'ol') {
          closeCurrentList();
          const startNum = parseInt(olMatch[2], 10);
          const startAttr = Number.isFinite(startNum) && startNum > 1 ? ` start="${startNum}"` : '';
          processedLines.push(`<ol class="chat-number-list"${startAttr}>`);
          currentListType = 'ol';
        }
        processedLines.push(`<li>${olMatch[3]}</li>`);
      } else {
        closeCurrentList();
        if (line.startsWith('&gt; ')) {
          processedLines.push(`<blockquote class="chat-blockquote">${line.slice(5)}</blockquote>`);
        } else if (!line.startsWith('<h1') && !line.startsWith('<h2') && !line.startsWith('<h3') && !line.startsWith('<h4') && !line.startsWith('<hr') && !line.startsWith('<pre') && !line.startsWith('<div') && !/^@@MATHBLOCKD\d+@@$/.test(line.trim())) {
          processedLines.push(`<p class="chat-paragraph">${line}</p>`);
        } else {
          processedLines.push(line);
        }
      }
    }
    closeCurrentList();

    // Replace citation markers & unescape Markdown punctuation BEFORE restoring KaTeX HTML so
    // LaTeX `\\` matrix line-breaks, `\_`, `\|`, and `[1]` inside `<annotation>` are NEVER corrupted.
    let finalHtml = processedLines.join("\n");
    const withCitations = finalHtml.replace(
      /<code\b[^>]*>[\s\S]*?<\/code>|(\\?)\[(u?\d+(?:[ \t]*,[ \t]*u?\d+)*)\](?:[ \t]*(?:<em>)?\([ \t]*(?:Trang|Page)[ \t]*(\d+)[ \t]*\)(?:<\/em>)?)?/gi,
      (match, escaped, markers, statedPage) => {
        if (!markers) return match;
        if (escaped) return renderUnverifiedCitation(match.slice(1));
        const ids = markers.split(",").map(marker => marker.trim());
        if (statedPage && (ids.length !== 1 || citations.get(Number(ids[0]))?.page !== Number(statedPage))) {
          return renderUnverifiedCitation(match);
        }
        if (!ids.some(id => citations.get(Number(id)))) return renderUnverifiedCitation(match);
        const seenSinglePages = new Set();
        return ids.map(id => {
          const citation = citations.get(Number(id));
          if (!citation) return renderUnverifiedCitation(`[${id}]`);
          if (singleDoc) {
            if (seenSinglePages.has(citation.page)) return "";
            seenSinglePages.add(citation.page);
          }
          return renderCitationButton(citation, `[${id}] `, { singleDoc });
        }).filter(Boolean).join(" ");
      }
    );
    let unescapedHtml = withCitations.replace(
      /(<(?:code|pre)\b[^>]*>[\s\S]*?<\/(?:code|pre)>)|\\([_*#|<>!~[\]\\`])/gi,
      (m, codeSpan, ch) => codeSpan ? codeSpan : ch
    );

    // Restore protected KaTeX math blocks LAST using callback `() => html` so `$$` / `$&` in annotations stay intact
    mathBlocks.forEach(({ token, html: mb }) => {
      unescapedHtml = unescapedHtml.replace(token, () => mb);
    });
    return unescapedHtml;
  }

  document.addEventListener("keydown", (e) => {
    const tgt = e.target;
    const tag = tgt && tgt.tagName ? tgt.tagName.toLowerCase() : "";
    const isRangeInput = tag === "input" && String(tgt.type || "").toLowerCase() === "range";
    const isEditable = tag === "input" || tag === "textarea" || tag === "select" || Boolean(tgt && tgt.isContentEditable);
    if (e.key === "Escape") {
      closeSidecarDrawer();
      if (isCompactViewport()) closeSidebarDrawer();
      if (agentMatrixPopover) agentMatrixPopover.classList.remove("open");
      syncMobileDrawerBackdrop();
      return;
    }
    if (isEditable || isRangeInput) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (newChatBtn) newChatBtn.click();
    }
    if (e.ctrlKey && e.key.toLowerCase() === "b") {
      e.preventDefault();
      toggleSidecar();
    }
  });

  // ==================== 11. INITIALIZATION & SESSION RESTORE ====================
  
  function handleCitationClick(event) {
    const button = event.target.closest(".inline-citation-badge");
    if (!button) return false;
    event.preventDefault();
    event.stopPropagation();
    let regions = [];
    let figureBox = null;
    try {
      if (button.dataset.regions) regions = JSON.parse(button.dataset.regions);
    } catch (_) {}
    try {
      if (button.dataset.figureBox) figureBox = JSON.parse(button.dataset.figureBox);
    } catch (_) {}
    const resolvedQuote = button.dataset.quote || "";
    const hasExplicitDoc = Boolean(String(button.dataset.doc || "").trim());
    if (hasExplicitDoc) {
      jumpToEvidence({
        page: button.dataset.page,
        document_id: button.dataset.doc,
        document_sha256: button.dataset.sha256,
        quote: resolvedQuote,
        regions,
        figureBox,
      });
    } else {
      jumpToPdfPage(button.dataset.page, button.dataset.doc, resolvedQuote, {
        exactDocument: false,
        regions,
        figureBox,
      });
    }
    return true;
  }

  document.getElementById("rdmReportBody")?.addEventListener("click", handleCitationClick);
  document.getElementById("rdmWriterDockBody")?.addEventListener("click", handleCitationClick);
  document.getElementById("sidecarReportPane")?.addEventListener("click", handleCitationClick);
  if (messageFeed) {
    messageFeed.addEventListener("click", (e) => {
      if (handleCitationClick(e)) return;

      const pageBtn = e.target.closest(".inline-page-badge");
      if (pageBtn) {
        e.preventDefault();
        e.stopPropagation();
        const pNum = pageBtn.dataset.page || 1;
        const dId = pageBtn.dataset.doc || state.selectedDocId;
        jumpToPdfPage(pNum, dId);
        return;
      }
    });
  }

  // ==================== PR 0: MOTION UI V2 FEATURE FLAG & SAFE ROLLBACK ====================
  const motionUiTelemetry = {
    pdfLoads: 0,
    duplicateEffects: 0,
    sourceErrors: 0,
    pollLatenciesMs: [],
  };
  let motionUiMode = "legacy";
  let motionWorkspaceV2Controller = null;
  let motionV2CleanupFns = [];

  function resolveInitialMotionUiMode(configObj = null) {
    try {
      const search = (typeof window !== "undefined" && window.location && typeof window.location.search === "string")
        ? window.location.search
        : "";
      if (search && typeof URLSearchParams !== "undefined") {
        const params = new URLSearchParams(search);
        const rawParam = String(params.get("motion_ui") || "").trim().toLowerCase();
        if (rawParam === "v2") return "v2";
        if (rawParam === "v1" || rawParam === "legacy" || rawParam === "off" || rawParam === "false") return "legacy";
      }
    } catch (_) {}
    try {
      if (typeof localStorage !== "undefined" && localStorage && typeof localStorage.getItem === "function") {
        const stored = String(localStorage.getItem("researchdesk_motion_ui") || "").trim().toLowerCase();
        if (stored === "v2") return "v2";
        if (stored === "v1" || stored === "legacy" || stored === "off") {
          localStorage.removeItem("researchdesk_motion_ui");
        }
      }
    } catch (_) {}
    const cfgFlag = String(
      (configObj && configObj.motion_ui) ||
      (typeof window !== "undefined" && window.__RESEARCHDESK_CONFIG__ && window.__RESEARCHDESK_CONFIG__.motion_ui) ||
      ""
    ).trim().toLowerCase();
    if (cfgFlag === "v2") return "v2";
    if (cfgFlag === "v1" || cfgFlag === "legacy" || cfgFlag === "off" || cfgFlag === "false") return "legacy";
    // Enable V2 Motion Workspace automatically in full browser runtime when the V2 module is loaded;
    // headless Node legacy harnesses that don't load motion-workspace.js safely stay in legacy mode.
    if (
      typeof window !== "undefined" &&
      window.ResearchDeskMotionWorkspace &&
      typeof window.ResearchDeskMotionWorkspace.createMotionWorkspaceController === "function" &&
      typeof document !== "undefined" &&
      document.getElementById("rdMotionWorkspace")
    ) {
      return "v2";
    }
    return "legacy";
  }

  function isMotionUiV2Enabled() {
    return motionUiMode === "v2";
  }

  function registerMotionV2Cleanup(fn) {
    if (typeof fn === "function") motionV2CleanupFns.push(fn);
  }

  function recordMotionUiMetric(metricName, value = 1) {
    if (metricName === "pollLatencyMs" && Number.isFinite(Number(value))) {
      motionUiTelemetry.pollLatenciesMs.push(Math.max(0, Math.round(Number(value))));
      if (motionUiTelemetry.pollLatenciesMs.length > 200) {
        motionUiTelemetry.pollLatenciesMs.shift();
      }
      return;
    }
    if (Object.prototype.hasOwnProperty.call(motionUiTelemetry, metricName) && typeof motionUiTelemetry[metricName] === "number") {
      motionUiTelemetry[metricName] += Number(value) || 1;
    }
  }

  function applyMotionUiMode(nextMode, { persist = false, refetchActiveRun = false } = {}) {
    const normalized = String(nextMode || "").trim().toLowerCase() === "v2" ? "v2" : "legacy";
    const prevMode = motionUiMode;
    motionUiMode = normalized;
    if (persist) {
      try {
        if (typeof localStorage !== "undefined" && localStorage && typeof localStorage.setItem === "function") {
          localStorage.setItem("researchdesk_motion_ui", normalized);
        }
      } catch (_) {}
    }
    if (typeof document !== "undefined" && document.body && document.body.classList) {
      document.body.classList.toggle("motion-ui-v2", normalized === "v2");
      document.body.dataset.motionUi = normalized;
    }
    if (normalized !== "v2") {
      while (motionV2CleanupFns.length > 0) {
        const fn = motionV2CleanupFns.pop();
        try { fn(); } catch (_) {}
      }
      if (motionWorkspaceV2Controller && typeof motionWorkspaceV2Controller.unmount === "function") {
        try { motionWorkspaceV2Controller.unmount(); } catch (_) {}
      }
      if (prevMode === "v2" && refetchActiveRun && state.activeRunId) {
        const currentRunId = state.activeRunId;
        Promise.resolve(fetch(`/api/runs/${encodeURIComponent(currentRunId)}`))
          .then(res => (res && res.ok ? res.json() : null))
          .then((runData) => {
            if (!runData || runData.id !== currentRunId) return;
            const meta = buildMotionSessionMeta(null, runData);
            if (agentMotionStudio && typeof agentMotionStudio.onLiveRunUpdate === "function") {
              agentMotionStudio.onLiveRunUpdate(runData, meta);
            }
            if (agentTheatre && typeof agentTheatre.onLiveRunUpdate === "function") {
              agentTheatre.onLiveRunUpdate(runData, meta);
            }
          })
          .catch(() => {});
      }
    } else if (motionWorkspaceV2Controller && typeof motionWorkspaceV2Controller.mount === "function") {
      try { motionWorkspaceV2Controller.mount(); } catch (_) {}
    }
    return motionUiMode;
  }

  const sharedPlaybackController = (
    sharedMotionSession &&
    window.ResearchDeskMotionPlayback &&
    typeof window.ResearchDeskMotionPlayback.createPlaybackController === "function"
  )
    ? window.ResearchDeskMotionPlayback.createPlaybackController({
        session: sharedMotionSession,
        isBusy: () => Boolean(
          activeWorkspaceView === "theatre" &&
          agentTheatre &&
          typeof agentTheatre.isBusyMounting === "function" &&
          agentTheatre.isBusyMounting()
        ),
        onCancelEffects: () => {
          if (agentTheatre && typeof agentTheatre.cancelPendingEffects === "function") {
            try { agentTheatre.cancelPendingEffects(); } catch (_) {}
          }
          if (sharedMotionSession) sharedMotionSession.resetEffects("transfer");
        },
      })
    : null;
  if (sharedPlaybackController) {
    window.ResearchDeskActivePlayback = sharedPlaybackController;
  }

  motionWorkspaceV2Controller = (
    sharedMotionSession &&
    window.ResearchDeskMotionWorkspace &&
    typeof window.ResearchDeskMotionWorkspace.createMotionWorkspaceController === "function"
  )
    ? window.ResearchDeskMotionWorkspace.createMotionWorkspaceController({
        session: sharedMotionSession,
        playback: sharedPlaybackController,
        getMountedDocId: () => (agentTheatre && typeof agentTheatre.getDebugState === "function" ? agentTheatre.getDebugState().mountedDocId : currentPdfDocId),
        renderReport: report => renderFullReport({
          report: report.text, warnings: report.warnings, answer_status: report.answerStatus,
          verification_status: report.verificationStatus, citation_references: report.citations,
          evidence: report.evidence, figures: report.figures, reasoning_trace: report.trace,
        }),
        mountReportFigures: (container, report, extraFigures = []) => {
          if (!container) return;
          const seen = new Set();
          const merged = [];
          for (const ref of [...(Array.isArray(report?.figures) ? report.figures : []), ...(Array.isArray(extraFigures) ? extraFigures : [])]) {
            if (!ref || !ref.document_id || !ref.figure_id) continue;
            const k = `${ref.document_id}:${ref.figure_id}`;
            if (seen.has(k)) continue;
            seen.add(k);
            merged.push(ref);
          }
          if (!merged.length) return;
          const citations = readCitationReferences(report || {}, report?.evidence || [], merged);
          const singleDoc = isSingleDocumentMode(report || {}, citations, report?.evidence || []);
          appendAnswerFigures(container, merged, { singleDoc });
        },
        onSwitchPane: (pane, mapMode = "orbital") => {
          if (pane === "map") {
            activeWorkspaceView = "motion";
            document.body.classList.add("view-motion");
            document.body.classList.remove("view-theatre");
            if (agentTheatre) agentTheatre.setVisible(false);
            if (agentMotionStudio) {
              const showClassic = mapMode === "classic";
              agentMotionStudio.setVisible(showClassic, { autoPlayIfReplay: false });
              if (showClassic && sharedMotionSession && typeof agentMotionStudio.syncToFrame === "function") {
                agentMotionStudio.syncToFrame(sharedMotionSession.getFrame());
              }
            }
          } else {
            activeWorkspaceView = "theatre";
            activeTheatrePane = pane;
            document.body.classList.add("view-theatre");
            document.body.classList.remove("view-motion");
            if (agentMotionStudio) agentMotionStudio.setVisible(false);
            if (agentTheatre) agentTheatre.setVisible(pane === "pdf");
          }
        },
        onMapModeChange: (mapMode, centerPane, frame) => {
          if (!agentMotionStudio) return;
          const showClassic = centerPane === "map" && mapMode === "classic";
          agentMotionStudio.setVisible(showClassic, { autoPlayIfReplay: false });
          if (showClassic && frame && typeof agentMotionStudio.syncToFrame === "function") {
            agentMotionStudio.syncToFrame(frame);
          }
        },
        onSyncClassicMap: (frame) => {
          if (agentMotionStudio && typeof agentMotionStudio.syncToFrame === "function") {
            agentMotionStudio.syncToFrame(frame);
          }
        },
        onUserPlaybackAction: () => {
          if (agentTheatre && typeof agentTheatre.resetManualScroll === "function") {
            agentTheatre.resetManualScroll();
          }
        },
        onSelectRun: (chosenRunId) => {
          const runsList = Array.isArray(state.activeSessionRuns) ? state.activeSessionRuns : [];
          const chosen = runsList.find(r => r && String(r.id) === String(chosenRunId));
          if (!chosen || !sharedMotionSession) return;
          const meta = buildMotionSessionMeta(null, chosen);
          const isLive = chosen.status === "processing" || chosen.status === "running" || chosen.status === "queued";
          sharedMotionSession.setViewingRun(chosen.id, chosen, meta);
          if (agentMotionStudio && typeof agentMotionStudio.openRunReplay === "function") {
            agentMotionStudio.openRunReplay(chosen, meta, { autoPlay: false });
          }
          if (agentTheatre && typeof agentTheatre.openRun === "function") {
            agentTheatre.openRun(chosen, meta);
          }
          if (!isLive) {
            const f = sharedMotionSession.getFrame(chosen.id);
            if (!f || f.hasHistoryGap || f.hasPrefixEviction || f.historyCoverage === "step_replay") {
              backfillPersistedMotionEvents(chosen.id).catch(() => {});
            }
          }
        },
        onJumpToEvidence: (item) => jumpToEvidence(item),
        onRequestResearchView: () => switchWorkspaceView("research"),
      })
    : null;

  motionUiMode = resolveInitialMotionUiMode();
  applyMotionUiMode(motionUiMode, { persist: false, refetchActiveRun: false });

  document.getElementById("rdmEnableBtn")?.addEventListener("click", () => {
    applyMotionUiMode("v2", { persist: true });
    switchWorkspaceView("theatre", { pane: "pdf" });
  });

  window.ResearchDeskMotionUI = {
    getMode: () => motionUiMode,
    isV2: () => isMotionUiV2Enabled(),
    setMode: (mode, opts = {}) => applyMotionUiMode(mode, { persist: Boolean(opts.persist), refetchActiveRun: opts.refetchActiveRun !== false }),
    disableV2AndRestore: (opts = {}) => applyMotionUiMode("legacy", { persist: Boolean(opts.persist), refetchActiveRun: opts.refetchActiveRun !== false }),
    renderFullReport,
    jumpToEvidence,
    resolveMotionDocumentStrict,
    backfillPersistedMotionEvents,
    getMetrics: () => ({
      mode: motionUiMode,
      pdfLoads: motionUiTelemetry.pdfLoads,
      duplicateEffects: motionUiTelemetry.duplicateEffects,
      sourceErrors: motionUiTelemetry.sourceErrors,
      pollLatenciesMs: motionUiTelemetry.pollLatenciesMs.slice(),
    }),
  };

  async function init() {
    try {
      await loadDocuments();
      await loadChatHistory();
      await loadSystemConfig();
      applyMotionUiMode(resolveInitialMotionUiMode(window.__RESEARCHDESK_CONFIG__ || null), {
        persist: false,
        refetchActiveRun: false,
      });

      // KHÔI PHỤC ĐOẠN CHAT ĐANG MỞ HOẶC ĐOẠN CHAT MỚI NHẤT TRÊN TRANG
      const savedSession = localStorage.getItem("researchdesk_active_session");
      if (savedSession && state.sessions.some(s => s.id === savedSession)) {
        await selectSession(savedSession);
      } else if (state.sessions.length > 0) {
        await selectSession(state.sessions[0].id);
      } else {
        resetToWelcomeScreen();
      }
    } catch (err) {
      console.error("Initialization error:", err);
    }
  }

  const authDialog = document.getElementById("workspaceAuthDialog");
  const authForm = document.getElementById("workspaceAuthForm");
  const authMessage = document.getElementById("workspaceAuthMessage");
  const passwordInput = document.getElementById("workspacePassword");
  const logoutButton = document.getElementById("workspaceLogout");

  authDialog.addEventListener("cancel", (event) => event.preventDefault());
  authForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const submitButton = authForm.querySelector("button[type=submit]");
    submitButton.disabled = true;
    authMessage.textContent = "";
    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({password: passwordInput.value}),
      });
      if (response.ok) {
        window.location.reload();
        return;
      }
      authMessage.textContent = response.status === 401
        ? "Mật khẩu không đúng."
        : "Không thể đăng nhập. Hãy thử lại sau.";
      passwordInput.focus();
    } catch {
      authMessage.textContent = "Không kết nối được tới ResearchDesk.";
    } finally {
      passwordInput.value = "";
      submitButton.disabled = false;
    }
  });

  logoutButton.addEventListener("click", async () => {
    try {
      const response = await fetch("/api/auth/logout", {method: "POST"});
      if (!response.ok) throw new Error("Logout failed");
      window.location.reload();
    } catch {
      showToast("Không thể đăng xuất. Hãy thử lại.", "error");
    }
  });

  async function startWorkspace() {
    try {
      const response = await fetch("/api/auth/status", {cache: "no-store"});
      if (!response.ok) throw new Error("Authentication status unavailable");
      const auth = await response.json();
      if (auth.authenticated) {
        state.publicDemoMode = Boolean(auth.public_demo_mode);
        state.adminAccess = auth.admin_access !== undefined ? Boolean(auth.admin_access) : !state.publicDemoMode;
        logoutButton.hidden = Boolean(auth.dev_mode || auth.public_demo_mode);
        await init();
        return;
      }
      authForm.hidden = !auth.configured;
      if (!auth.configured) {
        authMessage.textContent = "Máy chủ chưa cấu hình mật khẩu workspace.";
      }
    } catch {
      authForm.hidden = true;
      authMessage.textContent = "Không kết nối được tới ResearchDesk.";
    }
    authDialog.showModal();
  }

  startWorkspace();
});


// ==================== SLASH COMMANDS AUTOCOMPLETE SYSTEM ====================
const SLASH_COMMANDS = [
  {
    cmd: "/tom-tat",
    label: "Tóm tắt tài liệu",
    desc: "Tóm tắt tổng quan nội dung, đóng góp cốt lõi và kết quả chính của tài liệu nghiên cứu.",
    prompt: "Tóm tắt tổng quan nội dung, các đóng góp cốt lõi và kết quả chính của tài liệu nghiên cứu.",
    category: "Phân tích",
    icon: "⌘"
  },
  {
    cmd: "/so-sanh",
    label: "So sánh đối chiếu",
    desc: "So sánh chi tiết các tài liệu đã chọn về phương pháp, kiến trúc, ưu nhược điểm và benchmark.",
    prompt: "So sánh chi tiết các tài liệu đã chọn về phương pháp tiếp cận, kiến trúc kỹ thuật, ưu nhược điểm và kết quả thực nghiệm.",
    category: "Phân tích",
    icon: "⇄"
  },
  {
    cmd: "/dong-gop",
    label: "Đóng góp & Điểm mới",
    desc: "Trích xuất những điểm mới và đóng góp khoa học cốt lõi (Novel contributions).",
    prompt: "Trích xuất và phân tích các đóng góp khoa học mới (novelty & contributions) được đề xuất trong tài liệu.",
    category: "Phân tích",
    icon: "✦"
  },
  {
    cmd: "/phuong-phap",
    label: "Phương pháp & Kiến trúc",
    desc: "Phân tích chi tiết kiến trúc mô hình, pipeline thuật toán hoặc quy trình thực hiện.",
    prompt: "Phân tích chi tiết phương pháp đề xuất, kiến trúc mô hình/thuật toán và quy trình thực hiện.",
    category: "Kỹ thuật",
    icon: "⚙"
  },
  {
    cmd: "/kiem-chung",
    label: "Kiểm chứng sự thật",
    desc: "Fact-check đối soát thông tin dựa trên bằng chứng nguyên văn trích dẫn từ tài liệu.",
    prompt: "Kiểm chứng tính xác thực của thông tin sau dựa trên bằng chứng nguyên văn trích dẫn từ tài liệu: ",
    category: "Kiểm chứng",
    icon: "✓"
  },
  {
    cmd: "/so-lieu",
    label: "Bảng số liệu & Benchmark",
    desc: "Trích xuất toàn bộ bảng số liệu định lượng, kết quả benchmark và metric đánh giá.",
    prompt: "Trích xuất các số liệu thực nghiệm định lượng, bảng benchmark và metric so sánh hiệu năng quan trọng nhất.",
    category: "Kỹ thuật",
    icon: "▦"
  },
  {
    cmd: "/thuat-ngu",
    label: "Giải thích thuật ngữ",
    desc: "Liệt kê các thuật ngữ chuyên môn, khái niệm cốt lõi và từ viết tắt kèm định nghĩa.",
    prompt: "Liệt kê các thuật ngữ chuyên môn, khái niệm cốt lõi và từ viết tắt trong tài liệu kèm theo định nghĩa chi tiết.",
    category: "Khái niệm",
    icon: "§"
  },
  {
    cmd: "/trich-dan",
    label: "Bằng chứng nguyên văn",
    desc: "Trích xuất các đoạn văn nguyên văn quan trọng nhất (verbatim quotes) kèm vị trí và số trang.",
    prompt: "Trích xuất các đoạn văn nguyên văn quan trọng nhất (verbatim quotes) kèm vị trí/ngữ cảnh liên quan đến chủ đề: ",
    category: "Kiểm chứng",
    icon: "❝"
  },
  {
    cmd: "/khoang-trong",
    label: "Khoảng trống nghiên cứu",
    desc: "Chỉ ra các hạn chế (limitations) và hướng phát triển tương lai được tác giả đề cập.",
    prompt: "Chỉ ra các hạn chế (limitations), khoảng trống nghiên cứu (research gaps) và hướng phát triển tương lai được tác giả đề cập.",
    category: "Phân tích",
    icon: "◌"
  },
  {
    cmd: "/cau-hoi",
    label: "Tạo câu hỏi phản biện",
    desc: "Sinh 5-10 câu hỏi phản biện chuyên sâu và câu hỏi thảo luận học thuật.",
    prompt: "Tạo 5-10 câu hỏi phản biện chuyên sâu và câu hỏi thảo luận học thuật xoay quanh nội dung và giả định của bài báo.",
    category: "Học thuật",
    icon: "?"
  },
  {
    cmd: "/scout",
    label: "Dò quét nhanh (Scout)",
    desc: "Dò quét nhanh cấu trúc, mục lục, phạm vi chủ đề và các phần chính trong tài liệu.",
    prompt: "Dò quét nhanh cấu trúc, mục lục, phạm vi chủ đề và các phần chính trong toàn bộ tài liệu.",
    category: "Học thuật",
    icon: "/"
  },
  {
    cmd: "/cpu-min",
    label: "Chế độ CPU Min",
    desc: "Kích hoạt chế độ siêu nhẹ (Zero-Ollama, RAM < 100MB, tốc độ < 1 giây).",
    action: "set_mode_cpu_min",
    category: "Hệ thống",
    icon: "●"
  },
  {
    cmd: "/cpu-max",
    label: "Chế độ CPU Max",
    desc: "Kích hoạt chế độ đa tác nhân tối đa (Deep Reasoning, Full Fact-checking).",
    action: "set_mode_cpu_max",
    category: "Hệ thống",
    icon: "▲"
  },
  {
    cmd: "/xuat-bao-cao",
    label: "Xuất báo cáo Markdown",
    desc: "Tải toàn bộ kết quả nghiên cứu và bằng chứng hiện tại về máy dưới dạng file .md.",
    action: "export_report",
    category: "Hệ thống",
    icon: "↓"
  },
  {
    cmd: "/clear",
    label: "Xóa & Làm mới",
    desc: "Làm mới khung nhập và đặt lại trạng thái hiển thị.",
    action: "clear_input",
    category: "Hệ thống",
    icon: "✕"
  }
];

function initSlashCommandsAutosuggest({ textarea, container, onAction }) {
  if (!textarea || !container) return;

  const popup = document.createElement("div");
  popup.className = "slash-command-popup";
  popup.style.display = "none";
  container.appendChild(popup);

  let activeIndex = 0;
  let currentMatches = [];
  let isPopupOpen = false;

  function getBadgeClass(cat) {
    switch (cat) {
      case "Phân tích": return "slash-badge-phan-tich";
      case "Kỹ thuật": return "slash-badge-ky-thuat";
      case "Kiểm chứng": return "slash-badge-kiem-chung";
      case "Khái niệm": return "slash-badge-khai-niem";
      case "Học thuật": return "slash-badge-hoc-thuat";
      case "Hệ thống": return "slash-badge-he-thong";
      default: return "slash-badge-he-thong";
    }
  }

  function render(matches) {
    currentMatches = matches;
    if (matches.length === 0) {
      popup.innerHTML = `
        <div class="slash-empty-state">Không có lệnh nào khớp với từ khóa</div>
      `;
      popup.style.display = "flex";
      isPopupOpen = true;
      return;
    }

    if (activeIndex >= matches.length) activeIndex = 0;

    const listHtml = matches.map((m, idx) => `
      <li class="slash-command-item ${idx === activeIndex ? "active" : ""}" data-index="${idx}">
        <span class="slash-cmd-icon">${m.icon}</span>
        <div class="slash-cmd-main">
          <div class="slash-cmd-top-row">
            <span class="slash-cmd-name">${m.cmd}</span>
            <span class="slash-cmd-label">${m.label}</span>
            <span class="slash-cmd-badge ${getBadgeClass(m.category)}">${m.category}</span>
          </div>
          <span class="slash-cmd-desc">${m.desc}</span>
        </div>
      </li>
    `).join("");

    popup.innerHTML = `
      <ul class="slash-command-list">${listHtml}</ul>
      <div class="slash-command-footer">
        <div class="slash-hints">
          <span><kbd>↑</kbd> <kbd>↓</kbd> Di chuyển</span>
          <span><kbd>↵</kbd> hoặc <kbd>Tab</kbd> Chọn</span>
          <span><kbd>Esc</kbd> Đóng</span>
        </div>
      </div>
    `;

    popup.style.display = "flex";
    isPopupOpen = true;

    const activeEl = popup.querySelector(".slash-command-item.active");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });

    popup.querySelectorAll(".slash-command-item").forEach(itemEl => {
      itemEl.addEventListener("mousedown", (e) => {
        e.preventDefault();
        const idx = parseInt(itemEl.dataset.index, 10);
        executeSelection(currentMatches[idx]);
      });
    });
  }

  function close() {
    popup.style.display = "none";
    isPopupOpen = false;
    currentMatches = [];
    activeIndex = 0;
  }

  function executeSelection(item) {
    if (!item) return;

    if (item.action) {
      close();
      const val = textarea.value;
      const pos = textarea.selectionStart;
      const before = val.substring(0, pos);
      const after = val.substring(pos);
      const slashIdx = before.lastIndexOf("/");
      if (slashIdx !== -1) {
        textarea.value = (before.substring(0, slashIdx) + after).trim();
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
      }
      if (onAction) onAction(item.action, item);
      return;
    }

    // Show ONLY item.cmd (e.g. "/tom-tat ") in input box, NOT the entire long prompt!
    const val = textarea.value;
    const pos = textarea.selectionStart;
    const before = val.substring(0, pos);
    const after = val.substring(pos);
    const slashIdx = before.lastIndexOf("/");
    const prefix = slashIdx !== -1 ? before.substring(0, slashIdx) : "";
    
    const insertion = item.cmd + " ";
    textarea.value = prefix + insertion + after;
    close();

    textarea.dispatchEvent(new Event("input", { bubbles: true }));
    textarea.focus();
    const newPos = prefix.length + insertion.length;
    textarea.setSelectionRange(newPos, newPos);
  }

  // Keydown capture to intercept navigation and selection before form submissions
  textarea.addEventListener("keydown", (e) => {
    if (!isPopupOpen) return;

    if (e.key === "ArrowDown") {
      e.preventDefault();
      e.stopPropagation();
      activeIndex = (activeIndex + 1) % currentMatches.length;
      render(currentMatches);
      return;
    }

    if (e.key === "ArrowUp") {
      e.preventDefault();
      e.stopPropagation();
      activeIndex = (activeIndex - 1 + currentMatches.length) % currentMatches.length;
      render(currentMatches);
      return;
    }

    if (e.key === "Enter" || e.key === "Tab") {
      if (currentMatches.length > 0) {
        e.preventDefault();
        e.stopPropagation();
        executeSelection(currentMatches[activeIndex]);
        return;
      }
    }

    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
  }, true);

  // Input detection
  textarea.addEventListener("input", () => {
    const val = textarea.value;
    const pos = textarea.selectionStart;
    const before = val.substring(0, pos);

    const match = before.match(/(?:^|\s)\/([a-zA-Z0-9_-]*)$/);
    if (match) {
      const query = match[1].toLowerCase();
      const isCloud = Boolean(document.body && document.body.classList.contains("cloud-server-mode"));
      const filtered = SLASH_COMMANDS.filter(c => {
        if (isCloud && (c.action === "set_mode_cpu_min" || c.action === "set_mode_cpu_max")) {
          return false;
        }
        const cmdClean = c.cmd.replace(/^\//, "").toLowerCase();
        const lbl = c.label.toLowerCase();
        const d = c.desc.toLowerCase();
        return cmdClean.includes(query) || lbl.includes(query) || d.includes(query);
      });
      activeIndex = 0;
      render(filtered);
    } else {
      if (isPopupOpen) close();
    }
  });

  document.addEventListener("click", (e) => {
    if (isPopupOpen && !popup.contains(e.target) && e.target !== textarea) {
      close();
    }
  });
}


// Hook Slash Commands Autocomplete into Omni Input Dock
const monoInputEl = document.getElementById("promptInput");
const monoDockEl = document.querySelector(".input-dock-mono");
if (monoInputEl && monoDockEl) {
  initSlashCommandsAutosuggest({
    textarea: monoInputEl,
    container: monoDockEl,
    onAction: async (action) => {
      const notify = (msg, type = "info") => {
        if (typeof window.showResearchDeskToast === "function") {
          window.showResearchDeskToast(msg, type, 2800);
        }
      };
      if (action === "set_mode_cpu_min") {
        const btn = document.querySelector('.quick-select-btn[data-mode="cpu_min"]');
        if (btn) btn.click();
        notify("Đã chuyển sang chế độ CPU Min (siêu nhẹ, phản hồi nhanh).", "success");
      } else if (action === "set_mode_cpu_max") {
        const btn = document.querySelector('.quick-select-btn[data-mode="cpu_max"]');
        if (btn) btn.click();
      } else if (action === "export_report") {
        const exportBtns = document.querySelectorAll(".btn-export-md");
        const latestExportBtn = exportBtns.length ? exportBtns[exportBtns.length - 1] : null;
        if (latestExportBtn) {
          latestExportBtn.click();
        } else {
          notify("Chưa có báo cáo nào hoàn tất để tải xuống.", "warn");
        }
      } else if (action === "clear_input") {
        monoInputEl.value = "";
        monoInputEl.style.height = "48px";
        monoInputEl.dispatchEvent(new Event("input", { bubbles: true }));
        monoInputEl.focus();
      }
    }
  });
}
