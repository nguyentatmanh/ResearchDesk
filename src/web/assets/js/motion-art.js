/**
 * ResearchDesk — Motion Art & 7-Role Robot Visual System
 * Styled after ResearchDesk Motion Lab: 7 expressive gradient SVG robots with
 * blinking eyes, unique role accessories, crisp outline icons, and flippable cursors.
 * Guarantees unique SVG gradient IDs per render instance (`rdAvGrad_${uid}`).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.ResearchDeskMotionArt = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  const ROLE_ORDER = [
    "supervisor",
    "scout",
    "retrieval",
    "reader",
    "summarizer",
    "fact_checker",
    "writer",
  ];

  // Exact per-agent color palette — 7 maximally-separated hues across all views
  const ROLE_THEMES = {
    supervisor: {
      key: "supervisor",
      code: "Hub",
      label: "Supervisor",
      shortLabel: "Supervisor",
      subtitle: "Điều phối",
      runningSubtitle: "Đang điều phối",
      bio: "Phân rã truy vấn, điều phối 6 tác tử chuyên môn và tổng hợp quyết định giữa các vòng.",
      color: "#2563eb",
      light: "#60a5fa",
      softBg: "#eff6ff",
      border: "#93c5fd",
      ink: "#1d4ed8",
    },
    scout: {
      key: "scout",
      code: "A0",
      label: "Scout",
      shortLabel: "Scout",
      subtitle: "Khảo sát nguồn",
      runningSubtitle: "Đang khảo sát",
      bio: "Khảo sát phạm vi tài liệu, đối chiếu nguồn học thuật và kiểm tra tính sẵn sàng PDF.",
      color: "#7c3aed",
      light: "#a78bfa",
      softBg: "#f5f3ff",
      border: "#c4b5fd",
      ink: "#5b21b6",
    },
    retrieval: {
      key: "retrieval",
      code: "A1",
      label: "Retrieval",
      shortLabel: "Retrieval",
      subtitle: "Truy hồi",
      runningSubtitle: "Đang truy hồi",
      bio: "Truy hồi đoạn văn và vị trí trang tiềm năng từ toàn bộ kho tài liệu đã chọn.",
      color: "#0891b2",
      light: "#22d3ee",
      softBg: "#ecfeff",
      border: "#67e8f9",
      ink: "#0e7490",
    },
    reader: {
      key: "reader",
      code: "A2",
      label: "Reader",
      shortLabel: "Reader",
      subtitle: "Đọc hiểu",
      runningSubtitle: "Đang trích xuất",
      bio: "Đọc sâu văn bản PDF, trích xuất đoạn chứng cứ, bảng biểu, công thức và hình minh họa.",
      color: "#ea580c",
      light: "#fb923c",
      softBg: "#fff7ed",
      border: "#fdba74",
      ink: "#c2410c",
    },
    summarizer: {
      key: "summarizer",
      code: "A3",
      label: "Summarizer",
      shortLabel: "Summarizer",
      subtitle: "Tổng hợp",
      runningSubtitle: "Đang tổng hợp",
      bio: "Tổng hợp và đối chiếu bằng chứng đa tài liệu thành các luận điểm có cấu trúc.",
      color: "#db2777",
      light: "#f472b6",
      softBg: "#fdf2f8",
      border: "#f9a8d4",
      ink: "#be185d",
    },
    fact_checker: {
      key: "fact_checker",
      code: "A4",
      label: "Fact-Checker",
      shortLabel: "Fact-Checker",
      subtitle: "Kiểm chứng",
      runningSubtitle: "Đang kiểm chứng",
      bio: "Thẩm định chéo NLI từng nhận định với bằng chứng gốc (Ủng hộ / Mâu thuẫn / Chưa đủ dữ kiện).",
      color: "#16a34a",
      light: "#4ade80",
      softBg: "#f0fdf4",
      border: "#86efac",
      ink: "#15803d",
    },
    writer: {
      key: "writer",
      code: "A5",
      label: "Writer",
      shortLabel: "Writer",
      subtitle: "Viết báo cáo",
      runningSubtitle: "Đang viết báo cáo",
      bio: "Biên soạn báo cáo nghiên cứu kèm trích dẫn đối chiếu và kiểm toán xuất bản.",
      color: "#ca8a04",
      light: "#facc15",
      softBg: "#fefce8",
      border: "#fde047",
      ink: "#854d0e",
    },
  };

  function sanitizeId(raw) {
    return String(raw || "u").replace(/[^a-zA-Z0-9_-]/g, "_");
  }

  function escapeXml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function normalizeRole(role) {
    const r = String(role || "").trim().toLowerCase();
    if (r === "factchecker" || r === "fact-checker" || r === "verifier") return "fact_checker";
    if (r === "planner" || r === "hub") return "supervisor";
    return ROLE_THEMES[r] ? r : "supervisor";
  }

  function roleTheme(role) {
    return ROLE_THEMES[normalizeRole(role)];
  }

  function renderBotAccessory(role, theme) {
    switch (role) {
      case "supervisor":
        // Cute 3-peak crown on top of head
        return `<path d="M21 15 L23 7.5 L27.5 11.5 L30 6 L32.5 11.5 L37 7.5 L39 15 Z" fill="#f5b726" stroke="#ffffff" stroke-width="1.3" stroke-linejoin="round"/>`;
      case "scout":
        // Top glowing antenna + side headset cups
        return `<line x1="30" y1="14" x2="30" y2="7" stroke="${theme.color}" stroke-width="2.4" stroke-linecap="round"/><circle cx="30" cy="6" r="3" fill="${theme.light}" stroke="#ffffff" stroke-width="1.2"/><rect x="9.5" y="22" width="4.5" height="10" rx="2.2" fill="${theme.light}" stroke="#ffffff" stroke-width="1"/><rect x="46" y="22" width="4.5" height="10" rx="2.2" fill="${theme.light}" stroke="#ffffff" stroke-width="1"/>`;
      case "retrieval":
        // Magnifying glass held at bottom right
        return `<g transform="translate(36, 30)"><circle cx="7" cy="7" r="6" fill="#ecfeff" stroke="#101934" stroke-width="2"/><circle cx="7" cy="7" r="3.5" fill="#ffffff" opacity="0.7"/><line x1="11.5" y1="11.5" x2="16.5" y2="16.5" stroke="#101934" stroke-width="2.6" stroke-linecap="round"/></g>`;
      case "reader":
        // Open book held in front at bottom
        return `<g transform="translate(15, 37)"><path d="M2 2.5 C6 0.8 11 1 15 3.5 C19 1 24 0.8 28 2.5 L28 12.5 C24 10.8 19 11 15 13.5 C11 11 6 10.8 2 12.5 Z" fill="#ffffff" stroke="${theme.color}" stroke-width="1.8" stroke-linejoin="round"/><line x1="15" y1="3.5" x2="15" y2="13.5" stroke="${theme.color}" stroke-width="1.4"/></g>`;
      case "summarizer":
        // Sparkle star wand on top-right
        return `<line x1="44" y1="31" x2="51" y2="16" stroke="#db2777" stroke-width="2.2" stroke-linecap="round"/><path d="M51 9.5 L52.6 13.8 L57 15.2 L52.6 16.6 L51 21 L49.4 16.6 L45 15.2 L49.4 13.8 Z" fill="#ffd466" stroke="#ffffff" stroke-width="1"/>`;
      case "fact_checker":
        // Green verification shield with white checkmark at bottom-right
        return `<g transform="translate(36, 31)"><path d="M8 1 L15 3.6 V8.8 C15 13.4 11.8 16.4 8 18 C4.2 16.4 1 13.4 1 8.8 V3.6 Z" fill="#16a34a" stroke="#ffffff" stroke-width="1.5" stroke-linejoin="round"/><polyline points="5 9.2 7.3 11.6 11.4 7" fill="none" stroke="#ffffff" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></g>`;
      case "writer":
        // Sleek dark obsidian fountain pen with gold band contrasting against gold body
        return `<g transform="translate(41, 25) rotate(26)"><rect x="0" y="0" width="5.4" height="16" rx="1.4" fill="#1e293b" stroke="#ffffff" stroke-width="1.2"/><polygon points="0,16 5.4,16 2.7,21.5" fill="#f8fafc" stroke="#1e293b" stroke-width="0.9"/><rect x="0" y="11.5" width="5.4" height="2.6" fill="#facc15"/><rect x="0" y="0" width="5.4" height="3.2" rx="1" fill="#94a3b8"/></g>`;
      default:
        return "";
    }
  }

  /**
   * Renders a cute 60x58 ResearchDesk robot avatar SVG with unique gradient IDs per `uid`.
   * Preserves `rdAvGrad_${uid}` ID convention for automated uniqueness checks.
   */
  function renderAvatar(role, uid = "0", size = 52) {
    const key = normalizeRole(role);
    const t = ROLE_THEMES[key];
    const safeUid = sanitizeId(uid);
    const gradId = `rdAvGrad_${safeUid}`;
    const visorId = `rdAvVisor_${safeUid}`;
    const bodyGradId = `rdAvBody_${safeUid}`;
    const px = Number(size) || 52;
    const accessory = renderBotAccessory(key, t);

    return (
      `<svg class="rdm-avatar rdm-avatar-svg rdm-bot" width="${px}" height="${px}" viewBox="0 0 60 58" role="img" aria-label="${escapeXml(t.label)}" data-role="${key}">` +
      `<defs>` +
      `<linearGradient id="${gradId}" x1="0%" y1="0%" x2="100%" y2="100%">` +
      `<stop offset="0%" stop-color="${t.light}"/>` +
      `<stop offset="100%" stop-color="${t.color}"/>` +
      `</linearGradient>` +
      `<linearGradient id="${visorId}" x1="0%" y1="0%" x2="0%" y2="100%">` +
      `<stop offset="0%" stop-color="#314463"/>` +
      `<stop offset="100%" stop-color="#101934"/>` +
      `</linearGradient>` +
      `<linearGradient id="${bodyGradId}" x1="0%" y1="0%" x2="100%" y2="100%">` +
      `<stop offset="0%" stop-color="${t.color}"/>` +
      `<stop offset="100%" stop-color="${t.ink}"/>` +
      `</linearGradient>` +
      `</defs>` +
      // Ground drop shadow
      `<ellipse cx="30" cy="53.5" rx="14" ry="3.2" fill="rgba(21, 33, 57, 0.12)"/>` +
      // Cute rounded torso
      `<rect x="19" y="38.5" width="22" height="12.5" rx="6.2" fill="url(#${bodyGradId})" stroke="#ffffff" stroke-width="1.3"/>` +
      `<rect x="26" y="42.5" width="8" height="3.2" rx="1.6" fill="rgba(255,255,255,0.45)"/>` +
      // Side ear pods
      `<rect x="10.5" y="23" width="4.5" height="8.5" rx="2.2" fill="${t.color}"/>` +
      `<rect x="45" y="23" width="4.5" height="8.5" rx="2.2" fill="${t.color}"/>` +
      // Rounded robot head
      `<rect x="13.5" y="13.5" width="33" height="27" rx="11.5" fill="url(#${gradId})" stroke="#ffffff" stroke-width="1.5"/>` +
      // Subtle top gloss highlight
      `<path d="M21 16.5 H39" stroke="rgba(255,255,255,0.48)" stroke-width="2" stroke-linecap="round"/>` +
      // Dark face visor
      `<rect x="18" y="19.5" width="24" height="15.5" rx="7.2" fill="url(#${visorId})"/>` +
      // Blinking pill eyes + friendly smile
      `<g class="rdm-bot-eyes">` +
      `<rect x="22.8" y="24" width="4.2" height="6.2" rx="2.1" fill="#ffffff"/>` +
      `<rect x="33" y="24" width="4.2" height="6.2" rx="2.1" fill="#ffffff"/>` +
      `</g>` +
      `<path d="M27.4 31.8 Q30 33.7 32.6 31.8" fill="none" stroke="rgba(255,255,255,0.72)" stroke-width="1.4" stroke-linecap="round"/>` +
      // Role accessory
      accessory +
      `</svg>`
    );
  }

  function renderBrandMark(size = 30) {
    const px = Number(size) || 30;
    return (
      `<svg class="rdm-brand-mark" width="${px}" height="${px}" viewBox="0 0 36 36" fill="none" aria-hidden="true">` +
      `<path d="M18 4 L31 11.2 L18 18.4 L5 11.2 Z" fill="#285ef0"/>` +
      `<path d="M5 17.6 L18 24.8 L31 17.6" stroke="#4c7cf5" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>` +
      `<path d="M5 23.6 L18 30.8 L31 23.6" stroke="#8cb0ff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>` +
      `</svg>`
    );
  }

  function renderEqualizerWave(color = null) {
    const style = color ? ` style="color:${escapeXml(color)}"` : "";
    return `<span class="rdm-wave" aria-hidden="true"${style}><i></i><i></i><i></i><i></i></span>`;
  }

  function renderIcon(name, size = 16) {
    const px = Number(size) || 16;
    const base = `width="${px}" height="${px}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"`;
    const map = {
      screen: `<svg ${base}><rect x="3" y="4" width="18" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="18" x2="12" y2="21"/><line x1="7" y1="9" x2="17" y2="9"/><line x1="7" y1="13" x2="13" y2="13"/></svg>`,
      pdf: `<svg ${base}><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>`,
      map: `<svg ${base}><circle cx="12" cy="12" r="2.5"/><circle cx="12" cy="4" r="2"/><circle cx="19" cy="8" r="2"/><circle cx="19" cy="16" r="2"/><circle cx="12" cy="20" r="2"/><circle cx="5" cy="16" r="2"/><circle cx="5" cy="8" r="2"/><line x1="12" y1="6" x2="12" y2="9.5"/><line x1="17.2" y1="9" x2="14.2" y2="10.8"/><line x1="17.2" y1="15" x2="14.2" y2="13.2"/><line x1="12" y1="18" x2="12" y2="14.5"/><line x1="6.8" y1="15" x2="9.8" y2="13.2"/><line x1="6.8" y1="9" x2="9.8" y2="10.8"/></svg>`,
      report: `<svg ${base}><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>`,
      question: `<svg ${base}><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><line x1="8" y1="9" x2="16" y2="9"/><line x1="8" y1="13" x2="13" y2="13"/></svg>`,
      sliders: `<svg ${base}><line x1="4" y1="6" x2="20" y2="6"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="18" x2="20" y2="18"/><circle cx="9" cy="6" r="2" fill="currentColor"/><circle cx="15" cy="12" r="2" fill="currentColor"/><circle cx="11" cy="18" r="2" fill="currentColor"/></svg>`,
      down: `<svg ${base}><polyline points="6 9 12 15 18 9"/></svg>`,
      detail: `<svg ${base}><circle cx="12" cy="12" r="9"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`,
      history: `<svg ${base}><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>`,
      activity: `<svg ${base}><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>`,
      evidence: `<svg ${base}><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 12l10 5 10-5"/><path d="M2 17l10 5 10-5"/></svg>`,
      target: `<svg ${base}><circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/><line x1="2" y1="12" x2="5" y2="12"/><line x1="19" y1="12" x2="22" y2="12"/></svg>`,
      eye: `<svg ${base}><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>`,
      text: `<svg ${base}><line x1="4" y1="6" x2="20" y2="6"/><line x1="4" y1="12" x2="18" y2="12"/><line x1="4" y1="18" x2="14" y2="18"/></svg>`,
      shield: `<svg ${base}><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>`,
      parallel: `<svg ${base}><polyline points="16 3 21 3 21 8"/><line x1="4" y1="20" x2="21" y2="3"/><polyline points="21 16 21 21 16 21"/><line x1="15" y1="15" x2="21" y2="21"/><line x1="4" y1="4" x2="9" y2="9"/></svg>`,
      play: `<svg width="${px}" height="${px}" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="7 4 20 12 7 20 7 4"/></svg>`,
      pause: `<svg width="${px}" height="${px}" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4.5" height="16" rx="1"/><rect x="13.5" y="4" width="4.5" height="16" rx="1"/></svg>`,
      reset: `<svg ${base}><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>`,
      restart: `<svg ${base}><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>`,
      skipback: `<svg ${base}><polygon points="19 20 9 12 19 4 19 20" fill="currentColor" stroke="none"/><line x1="5" y1="5" x2="5" y2="19"/></svg>`,
      prev: `<svg ${base}><polygon points="19 20 9 12 19 4 19 20" fill="currentColor" stroke="none"/><line x1="5" y1="5" x2="5" y2="19"/></svg>`,
      skipforward: `<svg ${base}><polygon points="5 4 15 12 5 20 5 4" fill="currentColor" stroke="none"/><line x1="19" y1="5" x2="19" y2="19"/></svg>`,
      next: `<svg ${base}><polygon points="5 4 15 12 5 20 5 4" fill="currentColor" stroke="none"/><line x1="19" y1="5" x2="19" y2="19"/></svg>`,
      expand: `<svg ${base}><rect x="3" y="4" width="18" height="16" rx="2"/><rect x="13" y="12" width="5" height="5" rx="1" fill="currentColor" stroke="none"/></svg>`,
      focus: `<svg ${base}><rect x="3" y="4" width="18" height="16" rx="2"/><rect x="13" y="12" width="5" height="5" rx="1" fill="currentColor" stroke="none"/></svg>`,
      check: `<svg ${base}><polyline points="20 6 9 17 4 12"/></svg>`,
      checkCircle: `<svg ${base}><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`,
      quote: `<svg ${base}><path d="M3 21c3 0 7-1 7-8V5c0-1.25-.756-2.017-2-2H4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2 1 0 1 0 1 1v1c0 1-1 2-2 2s-1 .008-1 1.031V20c0 1 0 1 1 1z"/><path d="M15 21c3 0 7-1 7-8V5c0-1.25-.757-2.017-2-2h-4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2h.75c0 2.25.25 4-2.75 4v3c0 1 0 1 1 1z"/></svg>`,
      handoff: `<svg ${base}><path d="M5 12h14"/><polyline points="13 6 19 12 13 18"/></svg>`,
      verified: `<svg ${base}><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>`,
      rejected: `<svg ${base}><circle cx="12" cy="12" r="9"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`,
      warn: `<svg ${base}><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
      info: `<svg ${base}><circle cx="12" cy="12" r="9"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`,
      help: `<svg ${base}><circle cx="12" cy="12" r="9"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
      back: `<svg ${base}><polyline points="15 18 9 12 15 6"/></svg>`,
      live: `<svg ${base}><circle cx="12" cy="12" r="4" fill="currentColor"/><path d="M16.24 7.76a6 6 0 0 1 0 8.48"/><path d="M7.76 16.24a6 6 0 0 1 0-8.48"/></svg>`,
    };
    return map[name] || map.info;
  }

  /**
   * Renders a sharp SVG cursor pointer + solid colored pill tag matching ResearchDesk Motion Lab.
   */
  function renderCursor(role, label = null, opts = {}) {
    const key = normalizeRole(role);
    const t = ROLE_THEMES[key];
    const text = label || t.label;
    const flipCls = opts.flipped ? " is-flipped" : "";
    return (
      `<span class="rdm-cursor-wrap${flipCls}" data-role="${key}" style="--role-color:${t.color};--role-soft:${t.softBg};--role-ink:${t.ink}">` +
      `<svg class="rdm-cursor-arrow" width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">` +
      `<path d="M3.5 2.5 L19.8 11.4 L12.4 13.6 L9.3 20.8 Z" fill="${t.color}" stroke="#ffffff" stroke-width="1.9" stroke-linejoin="round"/>` +
      `</svg>` +
      `<span class="rdm-cursor-tag">${escapeXml(text)}</span>` +
      `</span>`
    );
  }

  return {
    ROLE_ORDER,
    ROLE_THEMES,
    normalizeRole,
    roleTheme,
    renderAvatar,
    renderBrandMark,
    renderEqualizerWave,
    renderIcon,
    renderCursor,
  };
});
