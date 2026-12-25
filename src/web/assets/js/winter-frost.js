/**
 * ResearchDesk — 4-Season Atmospheric Engine & Light/Dark Theme Controller
 * Seasons:
 *   - winter : Soft snowfall, uneven snowdrift peaks on composer ledge, fractal frost corners & shoulder wisps
 *   - spring : Hand-drawn peach blossom petals (hoa đào) & 5-petal blooms with 3D tumble, resting petals & corner twigs
 *   - autumn : Maple & golden autumn leaves (lá thu / lá vàng) with lazy pendulum glide, resting leaves & warm corners
 *   - rain   : Slanted shimmering raindrops with micro-splash arcs on composer rim, glass condensation & sliding beads
 *
 * Also manages unified Light / Dark theme switching (persisted in localStorage, synced across topbars & meta theme-color).
 */
(function () {
  "use strict";

  const LEVEL_STORAGE_KEY = "researchdesk_winter_frost_level";
  const SEASON_STORAGE_KEY = "researchdesk_season_theme";
  const COLOR_THEME_KEY = "researchdesk_color_theme";
  const BG_MOTION_KEY = "researchdesk_antigravity_bg";
  const VALID_SEASONS = ["winter", "spring", "autumn", "rain"];

  /* ==================== 1. UNIFIED LIGHT / DARK THEME CONTROLLER ==================== */
  const metaThemeColor = document.getElementById("metaThemeColor") || document.querySelector('meta[name="theme-color"]');
  const themeToggleBtns = [
    document.getElementById("themeToggleBtn"),
    document.getElementById("rdmThemeToggleBtn"),
  ].filter(Boolean);
  const seasonThemeChoiceBtns = Array.from(document.querySelectorAll(".season-theme-btn[data-theme-choice]"));

  function isDarkTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark" ||
      (document.body && document.body.classList.contains("dark"));
  }

  let onThemeChangeCallback = null;

  function applyColorTheme(mode, { persist = true } = {}) {
    const dark = mode === "dark";
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    if (document.body) {
      document.body.classList.toggle("dark", dark);
    }
    if (metaThemeColor) {
      metaThemeColor.setAttribute("content", dark ? "#0b0f19" : "#ffffff");
    }
    themeToggleBtns.forEach((btn) => {
      btn.setAttribute("aria-pressed", dark ? "true" : "false");
      btn.title = dark ? "Đang ở chế độ Tối — Bấm để chuyển sang Sáng" : "Đang ở chế độ Sáng — Bấm để chuyển sang Tối";
    });
    seasonThemeChoiceBtns.forEach((btn) => {
      const match = btn.dataset.themeChoice === (dark ? "dark" : "light");
      btn.classList.toggle("active", match);
      btn.setAttribute("aria-pressed", match ? "true" : "false");
    });
    if (persist) {
      try { localStorage.setItem(COLOR_THEME_KEY, dark ? "dark" : "light"); } catch (_) {}
    }
    try {
      window.dispatchEvent(new CustomEvent("researchdesk:themechange", { detail: { theme: dark ? "dark" : "light" } }));
    } catch (_) {}
    if (typeof onThemeChangeCallback === "function") {
      onThemeChangeCallback(dark);
    }
  }

  // Initialize color theme immediately on script load
  (function initTheme() {
    let initial = "light";
    try {
      const saved = localStorage.getItem(COLOR_THEME_KEY);
      if (saved === "dark" || saved === "light") initial = saved;
    } catch (_) {}
    applyColorTheme(initial, { persist: false });
  })();

  themeToggleBtns.forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      applyColorTheme(isDarkTheme() ? "light" : "dark", { persist: true });
    });
  });

  seasonThemeChoiceBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      applyColorTheme(btn.dataset.themeChoice === "dark" ? "dark" : "light", { persist: true });
    });
  });

  // Floating Antigravity Background Toggle ("Hiệu ứng hạt trôi nền": Bật / Tắt)
  const bgMotionBtns = Array.from(document.querySelectorAll(".season-bg-btn[data-bg-motion]"));
  let bgMotionEnabled = true;

  function applyBgMotion(enabled, { persist = true } = {}) {
    bgMotionEnabled = Boolean(enabled);
    if (document.body) {
      document.body.classList.toggle("antigravity-bg-off", !bgMotionEnabled);
    }
    bgMotionBtns.forEach((btn) => {
      const match = (btn.dataset.bgMotion === "on") === bgMotionEnabled;
      btn.classList.toggle("active", match);
      btn.setAttribute("aria-pressed", match ? "true" : "false");
    });
    if (persist) {
      try { localStorage.setItem(BG_MOTION_KEY, bgMotionEnabled ? "on" : "off"); } catch (_) {}
    }
    try {
      window.dispatchEvent(new CustomEvent("researchdesk:bgmotionchange", { detail: { enabled: bgMotionEnabled } }));
    } catch (_) {}
  }

  (function initBgMotion() {
    let initialOn = true;
    try {
      const saved = localStorage.getItem(BG_MOTION_KEY);
      if (saved === "off") initialOn = false;
    } catch (_) {}
    applyBgMotion(initialOn, { persist: false });
  })();

  bgMotionBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      applyBgMotion(btn.dataset.bgMotion !== "off", { persist: true });
    });
  });

  /* ==================== 2. 4-SEASON ATMOSPHERIC ENGINE ==================== */
  const snowCanvas = document.getElementById("winter-snow-canvas");
  const snowCapCanvas = document.getElementById("winterSnowCap");
  const frostCanvas = document.getElementById("winterFrostCrystals");
  const toggleBtn = document.getElementById("winterFrostToggleBtn");
  const seasonBtnIcon = document.getElementById("seasonBtnIcon");
  const levelBadge = document.getElementById("winterLevelBadge");
  const seasonPopover = document.getElementById("seasonThemePopover");
  const closeSeasonPopoverBtn = document.getElementById("closeSeasonPopoverBtn");
  const dockEl = document.querySelector(".input-dock-mono");

  if (!snowCanvas || !snowCapCanvas || !frostCanvas || !dockEl) return;

  // Explicit intensity control (Tắt=0, Nhẹ=1, Vừa=2, Mạnh=3) is the single source of truth
  // for falling seasonal particles (consistent with antigravity-bg.js's Bật/Tắt toggle), so
  // OS-level prefers-reduced-motion never silently freezes particles when the user selects a season.

  const SEASON_META = {
    winter: {
      label: "Mùa Đông · Tuyết rơi",
      badgeColor: "#2563eb",
      iconSvg:
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="2" x2="12" y2="22"></line><path d="M17 5l-5 4-5-4"></path><path d="M17 19l-5-4-5 4"></path><line x1="2" y1="12" x2="22" y2="12"></line><path d="M5 7l4 5-4 5"></path><path d="M19 7l-4 5 4 5"></path></svg>',
      levels: {
        0: { count: 0, speedMul: 0, gain: 0, vyBase: 0 },
        1: { count: 26, speedMul: 1.0, gain: 0.22, vyBase: 0.36 },
        2: { count: 66, speedMul: 1.8, gain: 0.46, vyBase: 0.66 },
        3: { count: 148, speedMul: 2.7, gain: 0.85, vyBase: 1.1 },
      },
    },
    spring: {
      label: "Mùa Xuân · Hoa đào rơi",
      badgeColor: "#db2777",
      iconSvg:
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 12c-1.5-3.5-4.5-6-2-8s5 1 2 8z"></path><path d="M12 12c3.5-1.5 6-4.5 8-2s-1 5-8 2z"></path><path d="M12 12c1.5 3.5 4.5 6 2 8s-5-1-2-8z"></path><path d="M12 12c-3.5 1.5-6 4.5-8 2s1-5 8-2z"></path><circle cx="12" cy="12" r="2" fill="currentColor"></circle></svg>',
      levels: {
        0: { count: 0, speedMul: 0, vyBase: 0 },
        1: { count: 22, speedMul: 1.0, vyBase: 0.68 },
        2: { count: 44, speedMul: 1.35, vyBase: 0.96 },
        3: { count: 78, speedMul: 1.75, vyBase: 1.28 },
      },
    },
    autumn: {
      label: "Mùa Thu · Lá vàng rơi",
      badgeColor: "#d97706",
      iconSvg:
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L9.5 8 4 7l3 5-4 3.5L9 17l-1 4 4-2 4 2-1-4 6-1.5-4-3.5 3-5-5.5 1L12 2z"></path><line x1="12" y1="19" x2="12" y2="23"></line></svg>',
      levels: {
        0: { count: 0, speedMul: 0, vyBase: 0 },
        1: { count: 18, speedMul: 1.0, vyBase: 0.72 },
        2: { count: 36, speedMul: 1.35, vyBase: 1.02 },
        3: { count: 62, speedMul: 1.7, vyBase: 1.36 },
      },
    },
    rain: {
      label: "Mùa Mưa · Hạt mưa rơi",
      badgeColor: "#0284c7",
      iconSvg:
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"></path></svg>',
      levels: {
        0: { count: 0, speedMul: 0, vyBase: 0 },
        1: { count: 42, speedMul: 1.0, vyBase: 7.4 },
        2: { count: 88, speedMul: 1.3, vyBase: 9.8 },
        3: { count: 148, speedMul: 1.65, vyBase: 12.6 },
      },
    },
  };

  let rawLevel = null;
  let rawSeason = null;
  try {
    rawLevel = localStorage.getItem(LEVEL_STORAGE_KEY);
    rawSeason = localStorage.getItem(SEASON_STORAGE_KEY);
  } catch (_) {}

  let level = rawLevel !== null && ["0", "1", "2", "3"].includes(rawLevel) ? parseInt(rawLevel, 10) : 1;
  let season = rawSeason && VALID_SEASONS.includes(rawSeason) ? rawSeason : "winter";
  let rafId = null;

  const STEP_PX = 6;
  const ROCK_RADIUS = 24;
  const CAP_TOP_OFFSET = 26;
  let snowCapWidth = 0;
  let snowCapHeight = 44;
  let snowHeights = [];
  let targetSnowHeights = [];
  let maxCapAt = [];
  let capNeedsRedraw = true;

  // Shared pools across seasons
  let particles = [];
  const edgeDrops = [];
  const MAX_EDGE_DROPS = 36;
  const settledItems = []; // Resting peach blossoms (spring) or autumn leaves (autumn) on composer ledge
  const rainSplashes = []; // Live micro-splashes & water crown arcs on composer ledge
  const MAX_RAIN_SPLASHES = 48;

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function getRockSurfaceY(x, w) {
    const base = CAP_TOP_OFFSET;
    if (x < ROCK_RADIUS) {
      const dx = ROCK_RADIUS - x;
      return base + (ROCK_RADIUS - Math.sqrt(Math.max(0, ROCK_RADIUS * ROCK_RADIUS - dx * dx)));
    }
    if (x > w - ROCK_RADIUS) {
      const dx = x - (w - ROCK_RADIUS);
      return base + (ROCK_RADIUS - Math.sqrt(Math.max(0, ROCK_RADIUS * ROCK_RADIUS - dx * dx)));
    }
    return base;
  }

  function getOuterRockEdgeX(side, y, dockRect) {
    const r = ROCK_RADIUS;
    if (y < dockRect.top + r) {
      const dy = Math.max(0, Math.min(r, dockRect.top + r - y));
      const inset = r - Math.sqrt(Math.max(0, r * r - dy * dy));
      return side === "left" ? dockRect.left + inset - 0.8 : dockRect.right - inset + 0.8;
    }
    if (y > dockRect.bottom - r) {
      const dy = Math.max(0, Math.min(r, y - (dockRect.bottom - r)));
      const inset = r - Math.sqrt(Math.max(0, r * r - dy * dy));
      return side === "left" ? dockRect.left + inset - 0.8 : dockRect.right - inset + 0.8;
    }
    return side === "left" ? dockRect.left - 0.8 : dockRect.right + 0.8;
  }

  function spawnEdgeDrop(side, y, dockRect, kind = "snow") {
    if (edgeDrops.length >= MAX_EDGE_DROPS) edgeDrops.shift();
    edgeDrops.push({
      side,
      kind,
      x: getOuterRockEdgeX(side, y, dockRect),
      y,
      vy: kind === "rain" ? 0.55 + Math.random() * 0.65 : 0.28 + Math.random() * 0.28,
      r: kind === "rain" ? 1.15 + Math.random() * 0.9 : 0.6 + Math.random() * 0.5,
      alpha: kind === "rain" ? 0.55 + Math.random() * 0.3 : 0.45 + Math.random() * 0.25,
      life: 1.0,
    });
  }

  /* ---------- WINTER SNOWDRIFT HEIGHTS ---------- */
  function initSnowHeights(w) {
    const count = Math.max(24, Math.ceil(w / STEP_PX) + 1);
    const rand = mulberry32(20261204);
    const nextTargets = new Array(count);
    const nextMax = new Array(count);

    for (let i = 0; i < count; i++) {
      const x = Math.min(w, i * STEP_PX);
      const edgeT = Math.min(x / 36, (w - x) / 36, 1);
      const peakProfile =
        13.5 +
        Math.sin(x * 0.017 + 0.4) * 4.2 +
        Math.sin(x * 0.041 + 2.1) * 2.6 +
        Math.cos(x * 0.089 + 0.9) * 1.4;
      nextMax[i] = Math.max(4.5, Math.min(23.0, peakProfile)) * Math.max(0.35, edgeT);

      const hill =
        Math.sin(x * 0.021 + 0.5) * 1.4 +
        Math.sin(x * 0.056 + 1.9) * 1.05 +
        Math.sin(x * 0.13 + 0.3) * 0.5 +
        (rand() - 0.5) * 0.55;
      const baseH = Math.max(0.8, (3.2 + hill) * edgeT);

      if (targetSnowHeights.length > 2) {
        const oldIdx = Math.min(targetSnowHeights.length - 1, Math.round((i / (count - 1)) * (targetSnowHeights.length - 1)));
        nextTargets[i] = Math.min(nextMax[i], Math.max(baseH, targetSnowHeights[oldIdx]));
      } else {
        nextTargets[i] = baseH;
      }
    }
    maxCapAt = nextMax;
    targetSnowHeights = nextTargets;
    if (snowHeights.length !== count) {
      snowHeights = nextTargets.slice();
    }
    capNeedsRedraw = true;
  }

  function seedSettledItems(w) {
    settledItems.length = 0;
    if (season !== "spring" && season !== "autumn") return;
    const rand = mulberry32(season === "spring" ? 20260201 : 20260915);
    const count = Math.min(18, Math.max(6, Math.round(w / 46)));
    for (let i = 0; i < count; i++) {
      const x = 18 + rand() * Math.max(20, w - 36);
      settledItems.push(makeSettledItem(x, rand));
    }
    capNeedsRedraw = true;
  }

  function makeSettledItem(x, randFn = Math.random) {
    if (season === "spring") {
      const springColors = [
        ["#fff1f5", "#f9a8d4"],
        ["#fce7f3", "#f472b6"],
        ["#ffe4e6", "#fda4af"],
        ["#fdf2f8", "#f472b6"],
      ];
      return {
        x,
        size: 5.5 + randFn() * 3.8,
        angle: (randFn() - 0.5) * 1.4,
        palette: springColors[Math.floor(randFn() * springColors.length)],
        isFullFlower: randFn() < 0.22,
        alpha: 0.72 + randFn() * 0.26,
      };
    }
    const autumnColors = [
      ["#fde68a", "#f59e0b"],
      ["#fed7aa", "#ea580c"],
      ["#fecaca", "#dc2626"],
      ["#fef08a", "#d97706"],
    ];
    return {
      x,
      size: 6.5 + randFn() * 4.2,
      angle: (randFn() - 0.5) * 1.3,
      palette: autumnColors[Math.floor(randFn() * autumnColors.length)],
      isMaple: randFn() < 0.55,
      alpha: 0.76 + randFn() * 0.22,
    };
  }

  function resizeSnowCap() {
    const rect = snowCapCanvas.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width));
    const h = Math.max(36, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    snowCapCanvas.width = Math.round(w * dpr);
    snowCapCanvas.height = Math.round(h * dpr);
    snowCapWidth = w;
    snowCapHeight = h;
    initSnowHeights(w);
    seedSettledItems(w);
  }

  function addSnowDepositAt(clientX, dockRect) {
    if (!snowHeights.length || snowCapWidth <= 0) return;
    const cfg = SEASON_META.winter.levels[level] || SEASON_META.winter.levels[1];
    const relX = Math.max(0, Math.min(snowCapWidth, clientX - dockRect.left));
    const centerIdx = Math.round(relX / STEP_PX);
    const radius = 5;
    const peakGain = cfg.gain * (0.75 + Math.random() * 0.5);

    for (let d = -radius; d <= radius; d++) {
      const idx = centerIdx + d;
      if (idx <= 1 || idx >= targetSnowHeights.length - 2) continue;
      const weight = Math.exp(-(d * d) / (2 * 2.1 * 2.1));
      const cap = maxCapAt[idx] || 14;
      targetSnowHeights[idx] = Math.min(cap, targetSnowHeights[idx] + peakGain * weight);
    }
    capNeedsRedraw = true;
  }

  function addSettledItemAt(clientX, dockRect) {
    if (snowCapWidth <= 0) return;
    const relX = Math.max(14, Math.min(snowCapWidth - 14, clientX - dockRect.left));
    const maxItems = season === "spring" ? 28 : 22;
    if (settledItems.length >= maxItems) settledItems.shift();
    settledItems.push(makeSettledItem(relX, Math.random));
    capNeedsRedraw = true;
  }

  function relaxMounds(dockRect) {
    const n = targetSnowHeights.length;
    if (n < 8) return;
    const slopeLimit = 1.45;
    let changed = false;

    for (let i = 1; i < n - 1; i++) {
      const diffRight = targetSnowHeights[i] - targetSnowHeights[i + 1];
      if (diffRight > slopeLimit) {
        const flow = (diffRight - slopeLimit) * 0.14;
        targetSnowHeights[i] -= flow;
        targetSnowHeights[i + 1] += flow;
        changed = true;
      } else if (diffRight < -slopeLimit) {
        const flow = (-diffRight - slopeLimit) * 0.14;
        targetSnowHeights[i + 1] -= flow;
        targetSnowHeights[i] += flow;
        changed = true;
      }
    }

    const edgeLimit = 8.5;
    for (let edgeIdx = 1; edgeIdx <= 4; edgeIdx++) {
      if (targetSnowHeights[edgeIdx] > edgeLimit) {
        targetSnowHeights[edgeIdx] -= (targetSnowHeights[edgeIdx] - edgeLimit) * 0.14;
        changed = true;
        if (Math.random() < 0.035) spawnEdgeDrop("left", dockRect.top + 8 + Math.random() * 6, dockRect, "snow");
      }
      const rIdx = n - 1 - edgeIdx;
      if (targetSnowHeights[rIdx] > edgeLimit) {
        targetSnowHeights[rIdx] -= (targetSnowHeights[rIdx] - edgeLimit) * 0.14;
        changed = true;
        if (Math.random() < 0.035) spawnEdgeDrop("right", dockRect.top + 8 + Math.random() * 6, dockRect, "snow");
      }
    }
    if (changed) capNeedsRedraw = true;
  }

  /* ==================== 3. ARTISAN SHAPE DRAWERS (PETALS, BLOSSOMS, LEAVES, DROPLETS) ==================== */

  // Delicate notched peach blossom petal (cánh hoa đào)
  function drawPeachPetal(ctx, size, palette, alpha) {
    const w = size * 0.68;
    const h = size;
    const grad = ctx.createLinearGradient(0, h * 0.45, 0, -h * 0.6);
    grad.addColorStop(0, palette[0]);
    grad.addColorStop(0.55, palette[1]);
    grad.addColorStop(1, palette[1]);

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.48);
    ctx.bezierCurveTo(-w * 1.15, h * 0.12, -w * 0.95, -h * 0.58, -w * 0.18, -h * 0.56);
    ctx.quadraticCurveTo(0, -h * 0.34, w * 0.18, -h * 0.56);
    ctx.bezierCurveTo(w * 0.95, -h * 0.58, w * 1.15, h * 0.12, 0, h * 0.48);
    ctx.closePath();
    ctx.fill();

    // Subtle delicate inner petal vein
    ctx.strokeStyle = isDarkTheme() ? "rgba(255, 228, 236, 0.35)" : "rgba(190, 24, 93, 0.18)";
    ctx.lineWidth = 0.55;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.38);
    ctx.lineTo(0, -h * 0.22);
    ctx.stroke();
    ctx.restore();
  }

  // Miniature 5-petal peach blossom (bông hoa đào nhỏ)
  function drawPeachBlossom(ctx, radius, palette, alpha) {
    ctx.save();
    ctx.globalAlpha = alpha;
    for (let k = 0; k < 5; k++) {
      ctx.save();
      ctx.rotate((k * Math.PI * 2) / 5);
      ctx.translate(0, -radius * 0.42);
      drawPeachPetal(ctx, radius * 0.92, palette, 1);
      ctx.restore();
    }
    // Warm golden stamen center
    ctx.fillStyle = "#fbbf24";
    ctx.beginPath();
    ctx.arc(0, 0, Math.max(1.1, radius * 0.17), 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // Authentic 5-lobed autumn maple leaf (lá phong thu)
  function drawMapleLeaf(ctx, size, palette, alpha) {
    const s = size * 0.58;
    const grad = ctx.createLinearGradient(0, s, 0, -s);
    grad.addColorStop(0, palette[0]);
    grad.addColorStop(1, palette[1]);

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, s * 0.65);
    ctx.lineTo(-s * 0.18, s * 0.42);
    ctx.lineTo(-s * 0.68, s * 0.48);
    ctx.lineTo(-s * 0.52, s * 0.12);
    ctx.lineTo(-s * 0.98, -s * 0.08);
    ctx.lineTo(-s * 0.46, -s * 0.22);
    ctx.lineTo(-s * 0.58, -s * 0.68);
    ctx.lineTo(-s * 0.22, -s * 0.46);
    ctx.lineTo(0, -s * 1.05);
    ctx.lineTo(s * 0.22, -s * 0.46);
    ctx.lineTo(s * 0.58, -s * 0.68);
    ctx.lineTo(s * 0.46, -s * 0.22);
    ctx.lineTo(s * 0.98, -s * 0.08);
    ctx.lineTo(s * 0.52, s * 0.12);
    ctx.lineTo(s * 0.68, s * 0.48);
    ctx.lineTo(s * 0.18, s * 0.42);
    ctx.closePath();
    ctx.fill();

    // Stem + crisp center veins
    ctx.strokeStyle = isDarkTheme() ? "rgba(254, 243, 199, 0.36)" : "rgba(120, 53, 15, 0.32)";
    ctx.lineWidth = 0.7;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(0, s * 1.02);
    ctx.lineTo(0, -s * 0.72);
    ctx.moveTo(0, s * 0.12);
    ctx.lineTo(-s * 0.55, -s * 0.08);
    ctx.moveTo(0, s * 0.12);
    ctx.lineTo(s * 0.55, -s * 0.08);
    ctx.stroke();
    ctx.restore();
  }

  // Graceful pointed golden leaf (lá vàng thu)
  function drawGoldenLeaf(ctx, size, palette, alpha) {
    const w = size * 0.46;
    const h = size * 0.78;
    const grad = ctx.createLinearGradient(-w, h, w, -h);
    grad.addColorStop(0, palette[0]);
    grad.addColorStop(1, palette[1]);

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, h);
    ctx.bezierCurveTo(-w * 1.25, h * 0.3, -w * 1.05, -h * 0.45, 0, -h);
    ctx.bezierCurveTo(w * 1.05, -h * 0.45, w * 1.25, h * 0.3, 0, h);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = isDarkTheme() ? "rgba(254, 243, 199, 0.38)" : "rgba(146, 64, 14, 0.3)";
    ctx.lineWidth = 0.65;
    ctx.beginPath();
    ctx.moveTo(0, h * 1.2);
    ctx.quadraticCurveTo(w * 0.08, 0, 0, -h * 0.82);
    ctx.stroke();
    ctx.restore();
  }

  /* ==================== 4. LEDGE CANVAS (.winter-snow-cap) RENDERER PER SEASON ==================== */
  function drawSnowCap() {
    if (snowCapWidth <= 0) return;
    const w = snowCapWidth;
    const h = snowCapHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const ctx = snowCapCanvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const dark = isDarkTheme();

    if (season === "winter") {
      if (!snowHeights.length) return;
      const startIdx = 1;
      const endIdx = snowHeights.length - 2;
      if (endIdx <= startIdx) return;

      const topPts = [];
      const basePts = [];
      for (let i = startIdx; i <= endIdx; i++) {
        const x = Math.min(w - 4, Math.max(4, i * STEP_PX));
        const rockY = getRockSurfaceY(x, w);
        const topY = Math.max(1.5, rockY - snowHeights[i]);
        topPts.push({ x, y: topY });
        basePts.push({ x, y: rockY });
      }

      ctx.beginPath();
      ctx.moveTo(basePts[0].x, basePts[0].y);
      ctx.lineTo(topPts[0].x, topPts[0].y);
      for (let i = 1; i < topPts.length; i++) {
        const prev = topPts[i - 1];
        const cur = topPts[i];
        ctx.quadraticCurveTo(prev.x, prev.y, (prev.x + cur.x) * 0.5, (prev.y + cur.y) * 0.5);
      }
      ctx.lineTo(topPts[topPts.length - 1].x, topPts[topPts.length - 1].y);
      for (let i = basePts.length - 1; i >= 0; i--) {
        ctx.lineTo(basePts[i].x, basePts[i].y);
      }
      ctx.closePath();

      const fillGrad = ctx.createLinearGradient(0, 2, 0, CAP_TOP_OFFSET + 14);
      if (dark) {
        fillGrad.addColorStop(0, "rgba(224, 242, 254, 0.42)");
        fillGrad.addColorStop(0.65, "rgba(186, 230, 253, 0.34)");
        fillGrad.addColorStop(1, "rgba(147, 197, 253, 0.44)");
      } else {
        fillGrad.addColorStop(0, "rgba(191, 219, 254, 0.62)");
        fillGrad.addColorStop(0.65, "rgba(210, 231, 254, 0.58)");
        fillGrad.addColorStop(1, "rgba(224, 240, 255, 0.65)");
      }
      ctx.fillStyle = fillGrad;
      ctx.fill();

      ctx.beginPath();
      ctx.moveTo(topPts[0].x, topPts[0].y);
      for (let i = 1; i < topPts.length; i++) {
        const prev = topPts[i - 1];
        const cur = topPts[i];
        ctx.quadraticCurveTo(prev.x, prev.y, (prev.x + cur.x) * 0.5, (prev.y + cur.y) * 0.5);
      }
      ctx.strokeStyle = dark ? "rgba(224, 242, 254, 0.68)" : "rgba(147, 197, 253, 0.72)";
      ctx.lineWidth = 1.1;
      ctx.lineCap = "round";
      ctx.stroke();
      return;
    }

    if (season === "spring" || season === "autumn") {
      // Resting fallen peach blossoms or autumn leaves along the curved composer ledge
      for (let i = 0; i < settledItems.length; i++) {
        const it = settledItems[i];
        const x = Math.min(w - 10, Math.max(10, it.x));
        const rockY = getRockSurfaceY(x, w);
        ctx.save();
        ctx.translate(x, rockY - it.size * 0.36);
        ctx.rotate(it.angle);
        ctx.scale(1, 0.62); // Gently flattened resting perspective on ledge
        if (season === "spring") {
          if (it.isFullFlower) drawPeachBlossom(ctx, it.size * 0.9, it.palette, it.alpha);
          else drawPeachPetal(ctx, it.size, it.palette, it.alpha);
        } else {
          if (it.isMaple) drawMapleLeaf(ctx, it.size, it.palette, it.alpha);
          else drawGoldenLeaf(ctx, it.size, it.palette, it.alpha);
        }
        ctx.restore();
      }
      return;
    }

    if (season === "rain") {
      // Subtle glistening wet rim & tiny water beads perched along top edge of composer
      ctx.beginPath();
      for (let x = 14; x <= w - 14; x += 4) {
        const ry = getRockSurfaceY(x, w);
        if (x === 14) ctx.moveTo(x, ry);
        else ctx.lineTo(x, ry);
      }
      ctx.strokeStyle = dark ? "rgba(125, 211, 252, 0.45)" : "rgba(56, 189, 248, 0.42)";
      ctx.lineWidth = 2.0;
      ctx.lineCap = "round";
      ctx.stroke();

      const rand = mulberry32(20260711);
      const beadCount = Math.min(20, Math.max(6, Math.round(w / 38)));
      for (let i = 0; i < beadCount; i++) {
        const bx = 22 + rand() * Math.max(20, w - 44);
        const by = getRockSurfaceY(bx, w);
        const br = 1.6 + rand() * 1.9;
        ctx.save();
        ctx.beginPath();
        ctx.ellipse(bx, by - br * 0.35, br * 1.25, br * 0.72, 0, Math.PI, 0, false);
        ctx.closePath();
        ctx.fillStyle = dark ? "rgba(186, 230, 253, 0.45)" : "rgba(125, 211, 252, 0.55)";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(bx - br * 0.35, by - br * 0.55, br * 0.28, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255, 255, 255, 0.82)";
        ctx.fill();
        ctx.restore();
      }
    }
  }

  function getRidgeClientY(clientX, dockRect) {
    const relX = Math.max(0, Math.min(snowCapWidth, clientX - dockRect.left));
    const rockY = getRockSurfaceY(relX, snowCapWidth);
    let moundH = 2.0;
    if (season === "winter" && snowHeights.length > 0) {
      const idx = Math.min(snowHeights.length - 1, Math.max(0, Math.round(relX / STEP_PX)));
      moundH = snowHeights[idx];
    }
    return dockRect.top - CAP_TOP_OFFSET + Math.max(1.5, rockY - moundH);
  }

  /* ==================== 5. CORNER OVERLAY ARTWORK (.winter-frost-overlay) PER SEASON ==================== */
  function drawBranch(ctx, x, y, angle, len, depth, rand, alpha, colorRgb) {
    if (depth <= 0 || len < 2.2) return;
    const x2 = x + Math.cos(angle) * len;
    const y2 = y + Math.sin(angle) * len;

    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = `rgba(${colorRgb}, ${alpha.toFixed(3)})`;
    ctx.lineWidth = Math.max(0.5, depth * 0.28);
    ctx.stroke();

    const subCount = depth > 2 ? 3 : 2;
    for (let i = 0; i < subCount; i++) {
      const t = 0.42 + (i / subCount) * 0.5;
      const sx = x + (x2 - x) * t;
      const sy = y + (y2 - y) * t;
      const side = i % 2 === 0 ? 1 : -1;
      const spread = side * (0.48 + rand() * 0.28);
      drawBranch(ctx, sx, sy, angle + spread, len * (0.48 + rand() * 0.16), depth - 1, rand, alpha * 0.84, colorRgb);
    }
  }

  function drawFrostCrystals() {
    const rect = frostCanvas.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width));
    const h = Math.max(60, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    frostCanvas.width = Math.round(w * dpr);
    frostCanvas.height = Math.round(h * dpr);

    const ctx = frostCanvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const dark = isDarkTheme();

    if (season === "winter") {
      const rand = mulberry32(20261202);
      const rgb = dark ? "186, 230, 253" : "125, 179, 240";
      const alphaMul = dark ? 0.62 : 1.0;

      const rightOrigins = [
        { x: w, y: h * 0.22, a: Math.PI - 0.18, len: 26, d: 4 },
        { x: w, y: h * 0.5, a: Math.PI + 0.08, len: 30, d: 4 },
        { x: w, y: h * 0.78, a: Math.PI + 0.34, len: 28, d: 4 },
        { x: w - 18, y: h, a: -Math.PI * 0.62, len: 22, d: 3 },
      ];
      rightOrigins.forEach((o) => drawBranch(ctx, o.x, o.y, o.a, o.len, o.d, rand, 0.36 * alphaMul, rgb));

      const leftOrigins = [
        { x: 0, y: h * 0.72, a: -0.24, len: 22, d: 3 },
        { x: 0, y: h * 0.94, a: -0.58, len: 26, d: 4 },
        { x: 24, y: h, a: -Math.PI * 0.36, len: 20, d: 3 },
      ];
      leftOrigins.forEach((o) => drawBranch(ctx, o.x, o.y, o.a, o.len, o.d, rand, 0.32 * alphaMul, rgb));

      for (let i = 0; i < 42; i++) {
        const isRight = i < 26;
        const px = isRight ? w - rand() * 88 : rand() * 68;
        const py = isRight ? rand() * h : h - rand() * (h * 0.58);
        const r = 0.6 + rand() * 1.4;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${rgb}, ${(0.16 + rand() * 0.22) * alphaMul})`;
        ctx.fill();
      }
      return;
    }

    if (season === "spring") {
      // Delicate corner peach blossom twigs (cành đào) + tiny blooms in outer corners
      const rand = mulberry32(20260214);
      const twigColor = dark ? "rgba(244, 114, 182, 0.32)" : "rgba(157, 23, 77, 0.22)";
      ctx.save();
      ctx.strokeStyle = twigColor;
      ctx.lineCap = "round";

      // Top-right graceful branch
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(w + 4, 10);
      ctx.quadraticCurveTo(w - 36, 18, w - 68, 42);
      ctx.moveTo(w - 28, 17);
      ctx.quadraticCurveTo(w - 34, 38, w - 48, 54);
      ctx.stroke();

      // Bottom-left graceful twig
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(-4, h - 10);
      ctx.quadraticCurveTo(26, h - 16, 52, h - 34);
      ctx.stroke();

      const cornerBlooms = [
        { x: w - 16, y: 16, r: 7.5 },
        { x: w - 44, y: 27, r: 6.2 },
        { x: w - 64, y: 40, r: 5.0 },
        { x: w - 46, y: 52, r: 5.4 },
        { x: 16, y: h - 16, r: 6.8 },
        { x: 42, y: h - 28, r: 5.2 },
      ];
      const pal = ["#fff1f5", "#f472b6"];
      cornerBlooms.forEach((b) => {
        ctx.save();
        ctx.translate(b.x, b.y);
        ctx.rotate(rand() * Math.PI * 2);
        drawPeachBlossom(ctx, b.r, pal, dark ? 0.56 : 0.48);
        ctx.restore();
      });

      // Soft drifting pink dust glints in corners
      for (let i = 0; i < 20; i++) {
        const px = i < 12 ? w - rand() * 82 : rand() * 64;
        const py = i < 12 ? rand() * (h * 0.7) : h - rand() * (h * 0.5);
        ctx.beginPath();
        ctx.arc(px, py, 0.8 + rand() * 1.4, 0, Math.PI * 2);
        ctx.fillStyle = dark ? "rgba(249, 168, 212, 0.25)" : "rgba(244, 114, 182, 0.22)";
        ctx.fill();
      }
      ctx.restore();
      return;
    }

    if (season === "autumn") {
      // Subtle warm golden botanical leaf accents in corners
      const rand = mulberry32(20261010);
      const leaves = [
        { x: w - 20, y: 20, s: 11, a: -0.6, maple: true, p: ["#fde68a", "#ea580c"] },
        { x: w - 46, y: 36, s: 8.5, a: 0.4, maple: false, p: ["#fef08a", "#d97706"] },
        { x: w - 18, y: h - 20, s: 9.5, a: 0.8, maple: true, p: ["#fed7aa", "#dc2626"] },
        { x: 20, y: h - 18, s: 10.5, a: -0.4, maple: true, p: ["#fde68a", "#f59e0b"] },
        { x: 44, y: h - 30, s: 7.5, a: 0.5, maple: false, p: ["#fef08a", "#ea580c"] },
      ];
      leaves.forEach((lf) => {
        ctx.save();
        ctx.translate(lf.x, lf.y);
        ctx.rotate(lf.a);
        const alpha = dark ? 0.42 : 0.34;
        if (lf.maple) drawMapleLeaf(ctx, lf.s, lf.p, alpha);
        else drawGoldenLeaf(ctx, lf.s, lf.p, alpha);
        ctx.restore();
      });

      for (let i = 0; i < 22; i++) {
        const px = i < 13 ? w - rand() * 86 : rand() * 68;
        const py = i < 13 ? rand() * h : h - rand() * (h * 0.55);
        ctx.beginPath();
        ctx.arc(px, py, 0.8 + rand() * 1.5, 0, Math.PI * 2);
        ctx.fillStyle = dark ? "rgba(251, 191, 36, 0.22)" : "rgba(217, 119, 6, 0.18)";
        ctx.fill();
      }
      return;
    }

    if (season === "rain") {
      // Translucent glass condensation water droplets clustered softly near outer corners
      const rand = mulberry32(20260722);
      for (let i = 0; i < 36; i++) {
        const isRight = i < 22;
        const px = isRight ? w - 6 - rand() * 84 : 6 + rand() * 66;
        const py = isRight ? 8 + rand() * (h - 16) : h - 8 - rand() * (h * 0.62);
        const r = 1.4 + rand() * 3.1;
        ctx.save();
        ctx.beginPath();
        ctx.ellipse(px, py, r * 0.88, r * 1.06, 0, 0, Math.PI * 2);
        ctx.fillStyle = dark ? "rgba(125, 211, 252, 0.14)" : "rgba(56, 189, 248, 0.13)";
        ctx.fill();
        ctx.strokeStyle = dark ? "rgba(186, 230, 253, 0.28)" : "rgba(2, 132, 199, 0.22)";
        ctx.lineWidth = 0.6;
        ctx.stroke();

        // Crisp water droplet specular highlight dot
        ctx.beginPath();
        ctx.arc(px - r * 0.28, py - r * 0.32, Math.max(0.45, r * 0.24), 0, Math.PI * 2);
        ctx.fillStyle = dark ? "rgba(255, 255, 255, 0.52)" : "rgba(255, 255, 255, 0.72)";
        ctx.fill();
        ctx.restore();
      }
    }
  }

  /* ==================== 6. PARTICLE SPAWNING & PHYSICS PER SEASON ==================== */
  let vw = window.innerWidth;
  let vh = window.innerHeight;
  const ZONE_HEIGHT = 210;

  function resizeSnowCanvas() {
    vw = window.innerWidth;
    vh = window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, vw <= 768 ? 1.5 : 2);
    snowCanvas.width = Math.round(vw * dpr);
    snowCanvas.height = Math.round(vh * dpr);
    snowCanvas.style.width = `${vw}px`;
    snowCanvas.style.height = `${vh}px`;
  }

  function getActiveVisibleHeight() {
    const vvH = window.visualViewport && window.visualViewport.height > 180 ? window.visualViewport.height : vh;
    return Math.min(vh, vvH);
  }

  function getLocalDockRect() {
    const r = dockEl.getBoundingClientRect();
    const cr = snowCanvas.getBoundingClientRect();
    return {
      left: r.left - cr.left,
      right: r.right - cr.left,
      top: r.top - cr.top,
      bottom: r.bottom - cr.top,
      width: r.width,
      height: r.height,
    };
  }

  function spawnParticle(initial) {
    const dockRect = getLocalDockRect();
    const visH = getActiveVisibleHeight();
    const cfg = (SEASON_META[season] || SEASON_META.winter).levels[level] || SEASON_META.winter.levels[1];

    if (season === "winter") {
      const spreadX = Math.max(240, dockRect.width + 60);
      const originX = dockRect.width > 0 ? dockRect.left - 30 : vw * 0.2;
      const zoneTop = Math.max(0, (dockRect.width > 0 ? dockRect.top : visH - 120) - ZONE_HEIGHT);
      const zoneBottom = dockRect.width > 0 ? dockRect.bottom + 14 : visH;
      const y = initial
        ? zoneTop + Math.random() * Math.max(80, zoneBottom - zoneTop)
        : zoneTop - Math.random() * 24;
      return {
        kind: "snow",
        x: originX + Math.random() * spreadX,
        y,
        r: 1.0 + Math.random() * 1.9,
        vy: cfg.vyBase + Math.random() * (0.45 * cfg.speedMul),
        vx: (Math.random() - 0.5) * 0.28 * Math.sqrt(cfg.speedMul || 1),
        phase: Math.random() * Math.PI * 2,
        alpha: 0.42 + Math.random() * 0.42,
        landed: false,
        meltTimer: 0,
      };
    }

    if (season === "spring") {
      const springPalettes = [
        ["#fff1f5", "#f9a8d4"],
        ["#fce7f3", "#f472b6"],
        ["#ffe4e6", "#fda4af"],
        ["#fdf2f8", "#ec4899"],
      ];
      return {
        kind: "spring",
        x: Math.random() * (vw + 80) - 40,
        y: initial ? Math.random() * visH : -16 - Math.random() * 48,
        size: (vw <= 768 ? 5.6 : 7.0) + Math.random() * 5.2,
        vy: cfg.vyBase * (0.72 + Math.random() * 0.65),
        vx: (0.28 + Math.random() * 0.45) * (Math.random() < 0.72 ? 1 : -0.5),
        phase: Math.random() * Math.PI * 2,
        swayAmp: 0.45 + Math.random() * 0.85,
        angle: Math.random() * Math.PI * 2,
        spinVel: (Math.random() - 0.5) * 0.045,
        flipPhase: Math.random() * Math.PI * 2,
        flipSpeed: 0.025 + Math.random() * 0.04,
        palette: springPalettes[Math.floor(Math.random() * springPalettes.length)],
        isFullFlower: Math.random() < 0.18,
        alpha: 0.68 + Math.random() * 0.28,
      };
    }

    if (season === "autumn") {
      const autumnPalettes = [
        ["#fef08a", "#f59e0b"],
        ["#fde68a", "#ea580c"],
        ["#fed7aa", "#dc2626"],
        ["#fcd34d", "#d97706"],
        ["#fca5a5", "#b91c1c"],
      ];
      return {
        kind: "autumn",
        x: Math.random() * (vw + 100) - 50,
        y: initial ? Math.random() * visH : -20 - Math.random() * 55,
        size: (vw <= 768 ? 7.8 : 9.6) + Math.random() * 6.4,
        vy: cfg.vyBase * (0.68 + Math.random() * 0.65),
        vx: (0.22 + Math.random() * 0.42) * (Math.random() < 0.68 ? 1 : -0.6),
        phase: Math.random() * Math.PI * 2,
        swayAmp: 0.75 + Math.random() * 1.15,
        angle: (Math.random() - 0.5) * 1.2,
        spinVel: (Math.random() - 0.5) * 0.032,
        flipPhase: Math.random() * Math.PI * 2,
        flipSpeed: 0.02 + Math.random() * 0.032,
        palette: autumnPalettes[Math.floor(Math.random() * autumnPalettes.length)],
        isMaple: Math.random() < 0.58,
        alpha: 0.72 + Math.random() * 0.24,
      };
    }

    // Rain streak
    const depth = 0.55 + Math.random() * 0.75;
    return {
      kind: "rain",
      x: Math.random() * (vw + 140) - 40,
      y: initial ? Math.random() * visH : -30 - Math.random() * 80,
      len: (12 + Math.random() * 16) * depth,
      vy: cfg.vyBase * depth,
      vx: -1.45 * depth * (0.85 + Math.random() * 0.3),
      width: 0.75 + depth * 0.7,
      alpha: 0.24 + depth * 0.34,
      depth,
    };
  }

  function spawnRainSplash(x, y) {
    if (rainSplashes.length >= MAX_RAIN_SPLASHES) rainSplashes.shift();
    const droplets = [];
    const n = 2 + Math.floor(Math.random() * 2);
    for (let i = 0; i < n; i++) {
      droplets.push({
        dx: (Math.random() - 0.5) * 2.4,
        dy: -(1.2 + Math.random() * 1.8),
        x: 0,
        y: 0,
        r: 0.75 + Math.random() * 0.6,
      });
    }
    rainSplashes.push({
      x,
      y,
      life: 1.0,
      maxRadius: 5.5 + Math.random() * 5.0,
      droplets,
    });
  }

  function syncParticlePool() {
    const meta = SEASON_META[season] || SEASON_META.winter;
    const baseCount = (meta.levels[level] || meta.levels[0]).count;
    const isMobile = window.innerWidth <= 768;
    const targetCount = isMobile ? Math.max(0, Math.round(baseCount * 0.62)) : baseCount;
    while (particles.length < targetCount) {
      particles.push(spawnParticle(true));
    }
    if (particles.length > targetCount) {
      particles.length = targetCount;
    }
  }

  // Interactive mouse brush over the composer ridge (snow-plow in winter, swirling petals/leaves in spring/autumn!)
  let lastMouseX = null;
  window.addEventListener("mousemove", (e) => {
    if (level === 0) return;
    const dockRect = dockEl.getBoundingClientRect();
    if (dockRect.width <= 0) return;

    const mx = e.clientX;
    const my = e.clientY;
    const dx = lastMouseX !== null ? mx - lastMouseX : 0;
    lastMouseX = mx;

    if (
      mx >= dockRect.left + 4 &&
      mx <= dockRect.right - 4 &&
      my >= dockRect.top - 28 &&
      my <= dockRect.top + 12
    ) {
      const relX = Math.max(0, Math.min(snowCapWidth, mx - dockRect.left));
      if (season === "winter" && snowHeights.length) {
        const centerIdx = Math.round(relX / STEP_PX);
        const pushDir = dx === 0 ? (Math.random() > 0.5 ? 1 : -1) : Math.sign(dx);
        const sweepSpeed = Math.min(18, Math.abs(dx));
        const radius = 4;

        for (let d = -radius; d <= radius; d++) {
          const idx = centerIdx + d;
          if (idx <= 0 || idx >= targetSnowHeights.length - 1) continue;
          const current = targetSnowHeights[idx];
          if (current <= 0.6) continue;
          const factor = 1 - Math.abs(d) / (radius + 1);
          const removed = Math.min(current - 0.4, (0.85 + sweepSpeed * 0.14) * factor);
          if (removed <= 0) continue;

          targetSnowHeights[idx] -= removed;
          snowHeights[idx] = Math.max(0.4, snowHeights[idx] - removed * 0.65);

          const pushIdx = idx + pushDir * 4;
          if (pushIdx > 1 && pushIdx < targetSnowHeights.length - 2) {
            targetSnowHeights[pushIdx] = Math.min(maxCapAt[pushIdx] || 18, targetSnowHeights[pushIdx] + removed * 0.45);
          } else if (Math.random() < 0.12) {
            spawnEdgeDrop(pushDir < 0 ? "left" : "right", dockRect.top + 8, dockRect, "snow");
          }
        }
        capNeedsRedraw = true;
      } else if ((season === "spring" || season === "autumn") && settledItems.length) {
        let movedAny = false;
        for (let i = settledItems.length - 1; i >= 0; i--) {
          if (Math.abs(settledItems[i].x - relX) < 26) {
            settledItems[i].x += (dx === 0 ? (Math.random() - 0.5) * 16 : Math.sign(dx) * 14);
            settledItems[i].angle += (Math.random() - 0.5) * 0.9;
            if (settledItems[i].x < 8 || settledItems[i].x > snowCapWidth - 8) {
              settledItems.splice(i, 1);
            }
            movedAny = true;
          }
        }
        if (movedAny) capNeedsRedraw = true;
      }
    }
  }, { passive: true });

  function clipOutsideRock(ctx, dockRect) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, vw, vh);
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(dockRect.left, dockRect.top, dockRect.width, dockRect.height, ROCK_RADIUS);
    } else {
      ctx.rect(dockRect.left, dockRect.top, dockRect.width, dockRect.height);
    }
    ctx.clip("evenodd");
  }

  let lastTs = performance.now();
  let tick = 0;

  function isSeasonPausedByView() {
    const cls = document.body && document.body.classList;
    return Boolean(
      document.hidden ||
      (cls && (
        cls.contains("rdm-v2-active") ||
        cls.contains("view-motion") ||
        cls.contains("view-theatre") ||
        cls.contains("rd-busy-run") ||
        cls.contains("rd-busy-upload")
      ))
    );
  }

  function animateSeason(now) {
    if (level === 0) return;
    const dt = Math.min(0.05, Math.max(0.008, (now - lastTs) / 1000));
    lastTs = now;
    tick += dt * 1.2;

    const ctx = snowCanvas.getContext("2d");
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, vw <= 768 ? 1.5 : 2);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, vw, vh);

    const dockRect = getLocalDockRect();
    const visH = getActiveVisibleHeight();
    const hasDock = dockRect.width > 0 && dockRect.height > 0;
    const dark = isDarkTheme();

    if (hasDock) {
      if (season === "winter") {
        relaxMounds(dockRect);
        let anyMoved = false;
        for (let j = 0; j < snowHeights.length; j++) {
          const diff = targetSnowHeights[j] - snowHeights[j];
          if (Math.abs(diff) > 0.005) {
            snowHeights[j] += diff * Math.min(1, dt * 3.0);
            anyMoved = true;
          }
        }
        if (anyMoved || capNeedsRedraw) {
          capNeedsRedraw = false;
          drawSnowCap();
        }
      } else if (capNeedsRedraw) {
        capNeedsRedraw = false;
        drawSnowCap();
      }
    }

    if (hasDock) clipOutsideRock(ctx, dockRect);
    else ctx.save();

    const stepMul = dt * 60;

    if (season === "winter" && hasDock) {
      const zoneTop = dockRect.top - ZONE_HEIGHT;
      const zoneBottom = dockRect.bottom + 14;
      const snowRgb = dark ? "224, 242, 254" : "147, 197, 253";
      const snowCoreRgb = dark ? "240, 249, 255" : "191, 219, 254";

      for (let i = 0; i < particles.length; i++) {
        const f = particles[i];
        if (!f.landed) {
          f.y += f.vy * stepMul;
          f.x += (f.vx + Math.sin(tick + f.phase) * 0.24) * stepMul;

          const overDockX = f.x >= dockRect.left + 8 && f.x <= dockRect.right - 8;
          if (overDockX) {
            const ridgeY = getRidgeClientY(f.x, dockRect);
            if (f.y >= ridgeY && f.y <= dockRect.top + 14) {
              f.landed = true;
              f.y = ridgeY;
              f.meltTimer = 0.28 + Math.random() * 0.22;
              addSnowDepositAt(f.x, dockRect);
            }
          }
          if (!f.landed && (f.y > zoneBottom || f.x < dockRect.left - 44 || f.x > dockRect.right + 44)) {
            particles[i] = spawnParticle(false);
            continue;
          }
        } else {
          f.meltTimer -= dt;
          if (f.meltTimer <= 0) {
            particles[i] = spawnParticle(false);
            continue;
          }
        }

        const fadeIn = Math.min(1, Math.max(0, (f.y - zoneTop) / 42));
        const fadeOut = f.landed ? Math.max(0, f.meltTimer / 0.45) : Math.min(1, Math.max(0, (zoneBottom - f.y) / 28));
        const alpha = f.alpha * fadeIn * fadeOut;
        if (alpha > 0.02) {
          ctx.beginPath();
          ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${snowRgb}, ${alpha.toFixed(3)})`;
          ctx.fill();
          if (f.r > 1.7) {
            ctx.beginPath();
            ctx.arc(f.x, f.y, f.r * 0.5, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(${snowCoreRgb}, ${(alpha * 0.9).toFixed(3)})`;
            ctx.fill();
          }
        }
      }
    } else if (season === "spring" || season === "autumn") {
      const breeze = Math.sin(tick * 0.42) * 0.45 + Math.cos(tick * 0.19) * 0.2;
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const sway = Math.sin(tick * 1.15 + p.phase) * p.swayAmp;
        p.y += p.vy * stepMul;
        p.x += (p.vx + breeze + sway * 0.55) * stepMul;
        p.angle += (p.spinVel + sway * 0.014) * stepMul;
        p.flipPhase += p.flipSpeed * stepMul;

        // Soft landing onto top composer ledge!
        if (hasDock && p.x >= dockRect.left + 12 && p.x <= dockRect.right - 12) {
          const ridgeY = getRidgeClientY(p.x, dockRect);
          if (p.y >= ridgeY - 3 && p.y <= ridgeY + 5 && Math.random() < 0.22) {
            addSettledItemAt(p.x, dockRect);
            particles[i] = spawnParticle(false);
            continue;
          }
        }

        if (p.y > visH + 26 || p.x < -70 || p.x > vw + 70) {
          particles[i] = spawnParticle(false);
          continue;
        }

        const flipScale = 0.34 + 0.66 * Math.abs(Math.cos(p.flipPhase));
        ctx.save();
        ctx.translate(p.x, p.y);
        ctx.rotate(p.angle);
        ctx.scale(1, flipScale);
        if (season === "spring") {
          if (p.isFullFlower) drawPeachBlossom(ctx, p.size * 0.82, p.palette, p.alpha);
          else drawPeachPetal(ctx, p.size, p.palette, p.alpha);
        } else {
          if (p.isMaple) drawMapleLeaf(ctx, p.size, p.palette, p.alpha);
          else drawGoldenLeaf(ctx, p.size, p.palette, p.alpha);
        }
        ctx.restore();
      }
    } else if (season === "rain") {
      const headRgb = dark ? "186, 230, 253" : "56, 189, 248";
      const tailRgb = dark ? "56, 189, 248" : "125, 211, 252";

      for (let i = 0; i < particles.length; i++) {
        const d = particles[i];
        d.x += d.vx * stepMul;
        d.y += d.vy * stepMul;

        // Hit top rounded ledge of composer -> micro splash crown + bouncing droplets!
        if (hasDock && d.x >= dockRect.left + 8 && d.x <= dockRect.right - 8) {
          const ridgeY = getRidgeClientY(d.x, dockRect);
          if (d.y >= ridgeY && d.y <= ridgeY + d.vy * stepMul + 8) {
            if (d.depth > 0.72) {
              spawnRainSplash(d.x, ridgeY + 1);
            }
            if (Math.random() < 0.04) {
              spawnEdgeDrop(d.x < (dockRect.left + dockRect.right) * 0.5 ? "left" : "right", dockRect.top + 10, dockRect, "rain");
            }
            particles[i] = spawnParticle(false);
            continue;
          }
        }

        if (d.y > visH + 24 || d.x < -60) {
          particles[i] = spawnParticle(false);
          continue;
        }

        const x2 = d.x - d.vx * (d.len / Math.max(1, d.vy));
        const y2 = d.y - d.len;
        const grad = ctx.createLinearGradient(x2, y2, d.x, d.y);
        grad.addColorStop(0, `rgba(${tailRgb}, 0)`);
        grad.addColorStop(0.65, `rgba(${tailRgb}, ${(d.alpha * 0.65).toFixed(3)})`);
        grad.addColorStop(1, `rgba(${headRgb}, ${d.alpha.toFixed(3)})`);

        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(d.x, d.y);
        ctx.strokeStyle = grad;
        ctx.lineWidth = d.width;
        ctx.lineCap = "round";
        ctx.stroke();
      }

      // Draw live micro-splash arcs & droplets bouncing off the composer rim
      for (let s = rainSplashes.length - 1; s >= 0; s--) {
        const sp = rainSplashes[s];
        sp.life -= dt * 3.1;
        if (sp.life <= 0) {
          rainSplashes.splice(s, 1);
          continue;
        }
        const t = 1 - sp.life;
        const rad = sp.maxRadius * (0.25 + 0.75 * t);
        ctx.beginPath();
        ctx.ellipse(sp.x, sp.y, rad, rad * 0.36, 0, Math.PI, 0, false);
        ctx.strokeStyle = `rgba(${headRgb}, ${(sp.life * 0.58).toFixed(3)})`;
        ctx.lineWidth = 0.9;
        ctx.stroke();

        for (let k = 0; k < sp.droplets.length; k++) {
          const dr = sp.droplets[k];
          dr.x += dr.dx * stepMul * 0.7;
          dr.dy += 0.14 * stepMul;
          dr.y += dr.dy * stepMul * 0.7;
          ctx.beginPath();
          ctx.arc(sp.x + dr.x, sp.y + dr.y, dr.r, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${headRgb}, ${(sp.life * 0.72).toFixed(3)})`;
          ctx.fill();
        }
      }
    }

    // Outer rock shoulder sliding wisps / water beads (Winter & Rain)
    if (hasDock && edgeDrops.length > 0) {
      const dropRgb = season === "rain"
        ? (dark ? "186, 230, 253" : "56, 189, 248")
        : (dark ? "224, 242, 254" : "147, 197, 253");
      for (let k = edgeDrops.length - 1; k >= 0; k--) {
        const d = edgeDrops[k];
        d.vy = Math.min(d.kind === "rain" ? 2.1 : 1.0, d.vy + 0.02 * stepMul);
        d.y += d.vy * stepMul;
        if (d.y <= dockRect.bottom - 6) {
          d.x = getOuterRockEdgeX(d.side, d.y, dockRect);
        }
        d.life -= dt * (d.y > dockRect.bottom - 14 ? 2.4 : 0.45);
        if (d.life <= 0 || d.y > dockRect.bottom + 20) {
          edgeDrops.splice(k, 1);
          continue;
        }
        ctx.beginPath();
        ctx.ellipse(d.x, d.y, d.r * 0.85, d.kind === "rain" ? d.r * 1.45 : d.r, 0, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${dropRgb}, ${(d.alpha * d.life).toFixed(3)})`;
        ctx.fill();
      }
    }

    ctx.restore();
    if (!isSeasonPausedByView()) {
      rafId = requestAnimationFrame(animateSeason);
    } else {
      rafId = null;
    }
  }

  /* ==================== 7. UI SYNC & POPOVER INTERACTIONS ==================== */
  function syncSeasonControlsUi() {
    const meta = SEASON_META[season] || SEASON_META.winter;
    const isOff = level === 0;
    document.body.classList.toggle("winter-frost-off", isOff);
    document.body.dataset.season = season;

    if (toggleBtn) {
      toggleBtn.classList.toggle("active", !isOff);
      toggleBtn.title = `${meta.label} (${isOff ? "Đang tắt" : `Mức ${level}`}) — Bấm để chọn mùa & cường độ`;
    }
    if (seasonBtnIcon) {
      seasonBtnIcon.innerHTML = meta.iconSvg;
    }
    if (levelBadge) {
      levelBadge.textContent = isOff ? "" : String(level);
      levelBadge.style.backgroundColor = meta.badgeColor;
    }
    if (seasonPopover) {
      seasonPopover.querySelectorAll(".season-option-btn[data-season]").forEach((btn) => {
        const active = btn.dataset.season === season;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      });
      seasonPopover.querySelectorAll(".season-level-btn[data-season-level]").forEach((btn) => {
        const active = parseInt(btn.dataset.seasonLevel || "0", 10) === level;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      });
    }
  }

  function applyState({ resetParticles = false } = {}) {
    syncSeasonControlsUi();
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (resetParticles) {
      particles = [];
      edgeDrops.length = 0;
      rainSplashes.length = 0;
      const clearCtx = snowCanvas.getContext("2d");
      if (clearCtx) clearCtx.clearRect(0, 0, vw, vh);
    }
    if (level > 0) {
      resizeSnowCap();
      drawSnowCap();
      drawFrostCrystals();
      syncParticlePool();
      if (!isSeasonPausedByView()) {
        lastTs = performance.now();
        rafId = requestAnimationFrame(animateSeason);
      }
    } else {
      particles = [];
      edgeDrops.length = 0;
      rainSplashes.length = 0;
      const ctx = snowCanvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, vw, vh);
    }
  }

  onThemeChangeCallback = () => {
    if (level > 0) {
      drawSnowCap();
      drawFrostCrystals();
    }
  };

  function setPopoverOpen(open) {
    if (!seasonPopover) return;
    const next = Boolean(open);
    seasonPopover.classList.toggle("open", next);
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", next ? "true" : "false");
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (seasonPopover) {
        setPopoverOpen(!seasonPopover.classList.contains("open"));
      } else {
        level = (level + 1) % 4;
        try { localStorage.setItem(LEVEL_STORAGE_KEY, String(level)); } catch (_) {}
        applyState();
      }
    });
  }

  if (closeSeasonPopoverBtn) {
    closeSeasonPopoverBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setPopoverOpen(false);
    });
  }

  if (seasonPopover) {
    seasonPopover.addEventListener("click", (e) => e.stopPropagation());

    seasonPopover.querySelectorAll(".season-option-btn[data-season]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const chosen = btn.dataset.season;
        if (!VALID_SEASONS.includes(chosen)) return;
        const seasonChanged = chosen !== season;
        season = chosen;
        if (level === 0) level = 1;
        try {
          localStorage.setItem(SEASON_STORAGE_KEY, season);
          localStorage.setItem(LEVEL_STORAGE_KEY, String(level));
        } catch (_) {}
        applyState({ resetParticles: seasonChanged });
      });
    });

    seasonPopover.querySelectorAll(".season-level-btn[data-season-level]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextLevel = parseInt(btn.dataset.seasonLevel || "1", 10);
        if (![0, 1, 2, 3].includes(nextLevel)) return;
        level = nextLevel;
        try { localStorage.setItem(LEVEL_STORAGE_KEY, String(level)); } catch (_) {}
        applyState({ resetParticles: false });
      });
    });

    document.addEventListener("click", (e) => {
      if (seasonPopover.classList.contains("open") && !seasonPopover.contains(e.target) && e.target !== toggleBtn) {
        setPopoverOpen(false);
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && seasonPopover.classList.contains("open")) {
        setPopoverOpen(false);
      }
    });
  }

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      if (level > 0) {
        resizeSnowCap();
        drawSnowCap();
        drawFrostCrystals();
      }
    });
    ro.observe(dockEl);
  }

  function syncSeasonVisibility() {
    if (level === 0) return;
    if (isSeasonPausedByView()) {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      const ctx = snowCanvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, vw, vh);
    } else if (!rafId) {
      lastTs = performance.now();
      rafId = requestAnimationFrame(animateSeason);
    }
  }

  window.addEventListener("resize", () => {
    resizeSnowCanvas();
    if (level > 0 && !isSeasonPausedByView()) {
      resizeSnowCap();
      drawSnowCap();
      drawFrostCrystals();
      syncParticlePool();
    }
    syncSeasonVisibility();
  });

  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", () => {
      if (level <= 0) return;
      const visH = getActiveVisibleHeight();
      for (let i = 0; i < particles.length; i++) {
        if (particles[i].y > visH + 30) {
          particles[i] = spawnParticle(true);
        }
      }
      syncSeasonVisibility();
    });
  }

  document.addEventListener("visibilitychange", syncSeasonVisibility);
  if (typeof MutationObserver !== "undefined" && document.body) {
    new MutationObserver(syncSeasonVisibility).observe(document.body, { attributes: true, attributeFilter: ["class"] });
  }

  window.ResearchDeskAtmosphere = {
    setSeason: (s) => {
      if (!VALID_SEASONS.includes(s)) return;
      season = s;
      if (level === 0) level = 1;
      try {
        localStorage.setItem(SEASON_STORAGE_KEY, season);
        localStorage.setItem(LEVEL_STORAGE_KEY, String(level));
      } catch (_) {}
      applyState({ resetParticles: true });
    },
    setLevel: (lv) => {
      const n = parseInt(lv, 10);
      if (![0, 1, 2, 3].includes(n)) return;
      level = n;
      try { localStorage.setItem(LEVEL_STORAGE_KEY, String(level)); } catch (_) {}
      applyState({ resetParticles: false });
    },
    setTheme: (t) => applyColorTheme(t === "dark" ? "dark" : "light", { persist: true }),
    setBgMotion: (on) => applyBgMotion(Boolean(on), { persist: true }),
    getState: () => ({ season, level, theme: isDarkTheme() ? "dark" : "light", bgMotion: bgMotionEnabled }),
  };

  resizeSnowCanvas();
  applyState({ resetParticles: true });
})();
