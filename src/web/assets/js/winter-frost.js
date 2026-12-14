/**
 * Antigravity Winter Frost & Snowfall Effect for MaX2 Input Dock
 * - 4-state cycle: 1 (Light) -> 2 (Faster) -> 3 (Dense Blizzard) -> 0 (Off)
 * - Natural uneven snowdrift peaks (chỗ cao chỗ thấp) hugging the 24px rounded-rect rock ledge
 * - Strict evenodd clipping: snow & edge slides NEVER enter inside .input-dock-mono
 * - Ultra-fine edge slides fall straight down outside the left/right rock shoulders
 */
(function () {
  const STORAGE_KEY = "researchdesk_winter_frost_level";
  const snowCanvas = document.getElementById("winter-snow-canvas");
  const snowCapCanvas = document.getElementById("winterSnowCap");
  const frostCanvas = document.getElementById("winterFrostCrystals");
  const toggleBtn = document.getElementById("winterFrostToggleBtn");
  const levelBadge = document.getElementById("winterLevelBadge");
  const dockEl = document.querySelector(".input-dock-mono");

  if (!snowCanvas || !snowCapCanvas || !frostCanvas || !dockEl) return;

  const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const SNOW_LEVELS = {
    0: { label: "Tắt hiệu ứng tuyết", count: 0, speedMul: 0, gain: 0, vyBase: 0 },
    1: { label: "Tuyết rơi nhẹ (Mức 1)", count: 24, speedMul: 1.0, gain: 0.22, vyBase: 0.36 },
    2: { label: "Tuyết rơi nhanh (Mức 2)", count: 68, speedMul: 1.85, gain: 0.48, vyBase: 0.68 },
    3: { label: "Tuyết dày & nhanh (Mức 3)", count: 165, speedMul: 2.85, gain: 0.88, vyBase: 1.15 },
  };

  let rawSaved = localStorage.getItem(STORAGE_KEY);
  let level = rawSaved !== null && ["0", "1", "2", "3"].includes(rawSaved) ? parseInt(rawSaved, 10) : 1;
  let rafId = null;

  const STEP_PX = 6;
  const ROCK_RADIUS = 24;
  const CAP_TOP_OFFSET = 26; // .winter-snow-cap top: -26px
  let snowCapWidth = 0;
  let snowCapHeight = 44;
  let snowHeights = [];
  let targetSnowHeights = [];
  let maxCapAt = [];
  let capNeedsRedraw = true;

  // Ultra-fine wisps that slide off the outer left/right rock shoulders and fall straight down
  const edgeDrops = [];
  const MAX_EDGE_DROPS = 36;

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

  // Exact y (in snowCapCanvas coordinates) of the 24px rounded-rect rock top border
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

  function initSnowHeights(w) {
    const count = Math.max(24, Math.ceil(w / STEP_PX) + 1);
    const rand = mulberry32(20261204);
    const nextTargets = new Array(count);
    const nextMax = new Array(count);

    for (let i = 0; i < count; i++) {
      const x = Math.min(w, i * STEP_PX);
      const edgeT = Math.min(x / 36, (w - x) / 36, 1);

      // Uneven natural mountain peak capacities (valleys ~7px, peaks ~21px — never a flat plateau!)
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

  function spawnEdgeDrop(side, y, dockRect) {
    if (edgeDrops.length >= MAX_EDGE_DROPS) edgeDrops.shift();
    edgeDrops.push({
      side,
      x: getOuterRockEdgeX(side, y, dockRect),
      y,
      vy: 0.28 + Math.random() * 0.28,
      r: 0.6 + Math.random() * 0.5,
      alpha: 0.45 + Math.random() * 0.25,
      life: 1.0,
    });
  }

  function addSnowDepositAt(clientX, dockRect) {
    if (!snowHeights.length || snowCapWidth <= 0) return;
    const cfg = SNOW_LEVELS[level] || SNOW_LEVELS[1];
    const relX = Math.max(0, Math.min(snowCapWidth, clientX - dockRect.left));
    const centerIdx = Math.round(relX / STEP_PX);
    const radius = 5;
    const peakGain = cfg.gain * (0.75 + Math.random() * 0.5);

    for (let d = -radius; d <= radius; d++) {
      const idx = centerIdx + d;
      if (idx <= 1 || idx >= targetSnowHeights.length - 2) continue;
      const weight = Math.exp(-(d * d) / (2 * 2.1 * 2.1));
      const cap = maxCapAt[idx] || 14;
      const nextVal = targetSnowHeights[idx] + peakGain * weight;
      targetSnowHeights[idx] = Math.min(cap, nextVal);
    }
    capNeedsRedraw = true;
  }

  function relaxMounds(dockRect) {
    const n = targetSnowHeights.length;
    if (n < 8) return;
    const slopeLimit = 1.45; // Allows steeper natural peaks before gentle sliding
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

    // Only avalanche along the border once snow actually piles up high (> 8.5px) on the shoulders
    const edgeLimit = 8.5;
    for (let edgeIdx = 1; edgeIdx <= 4; edgeIdx++) {
      if (targetSnowHeights[edgeIdx] > edgeLimit) {
        const spill = (targetSnowHeights[edgeIdx] - edgeLimit) * 0.14;
        targetSnowHeights[edgeIdx] -= spill;
        changed = true;
        if (Math.random() < 0.035) {
          spawnEdgeDrop("left", dockRect.top + 8 + Math.random() * 6, dockRect);
        }
      }
      const rIdx = n - 1 - edgeIdx;
      if (targetSnowHeights[rIdx] > edgeLimit) {
        const spill = (targetSnowHeights[rIdx] - edgeLimit) * 0.14;
        targetSnowHeights[rIdx] -= spill;
        changed = true;
        if (Math.random() < 0.035) {
          spawnEdgeDrop("right", dockRect.top + 8 + Math.random() * 6, dockRect);
        }
      }
    }

    if (changed) capNeedsRedraw = true;
  }

  function drawSnowCap() {
    if (!snowHeights.length || snowCapWidth <= 0) return;
    const w = snowCapWidth;
    const h = snowCapHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const ctx = snowCapCanvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Start & end cleanly inside the outer rock corners (x = 4 .. w - 4)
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

    // Fill area strictly between top snow contour and curved rock surface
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
    fillGrad.addColorStop(0, "rgba(191, 219, 254, 0.62)");
    fillGrad.addColorStop(0.65, "rgba(210, 231, 254, 0.58)");
    fillGrad.addColorStop(1, "rgba(224, 240, 255, 0.65)");
    ctx.fillStyle = fillGrad;
    ctx.fill();

    // Soft pale-blue upper ridge stroke
    ctx.beginPath();
    ctx.moveTo(topPts[0].x, topPts[0].y);
    for (let i = 1; i < topPts.length; i++) {
      const prev = topPts[i - 1];
      const cur = topPts[i];
      ctx.quadraticCurveTo(prev.x, prev.y, (prev.x + cur.x) * 0.5, (prev.y + cur.y) * 0.5);
    }
    ctx.strokeStyle = "rgba(147, 197, 253, 0.72)";
    ctx.lineWidth = 1.1;
    ctx.lineCap = "round";
    ctx.stroke();
  }

  function getRidgeClientY(clientX, dockRect) {
    const relX = Math.max(0, Math.min(snowCapWidth, clientX - dockRect.left));
    const rockY = getRockSurfaceY(relX, snowCapWidth);
    let moundH = 3.0;
    if (snowHeights.length > 0) {
      const idx = Math.min(snowHeights.length - 1, Math.max(0, Math.round(relX / STEP_PX)));
      moundH = snowHeights[idx];
    }
    return dockRect.top - CAP_TOP_OFFSET + Math.max(1.5, rockY - moundH);
  }

  function drawBranch(ctx, x, y, angle, len, depth, rand, alpha) {
    if (depth <= 0 || len < 2.2) return;
    const x2 = x + Math.cos(angle) * len;
    const y2 = y + Math.sin(angle) * len;

    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = `rgba(125, 179, 240, ${alpha.toFixed(3)})`;
    ctx.lineWidth = Math.max(0.5, depth * 0.28);
    ctx.stroke();

    if (depth >= 2) {
      const midX = x + (x2 - x) * 0.52;
      const midY = y + (y2 - y) * 0.52;
      const spread = 0.5 + rand() * 0.18;
      drawBranch(ctx, midX, midY, angle - spread, len * 0.5, depth - 1, rand, alpha * 0.82);
      drawBranch(ctx, midX, midY, angle + spread, len * 0.5, depth - 1, rand, alpha * 0.82);
    }
    drawBranch(ctx, x2, y2, angle + (rand() - 0.5) * 0.14, len * 0.72, depth - 1, rand, alpha * 0.88);
  }

  function drawFrostCrystals() {
    const rect = dockEl.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(80, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    frostCanvas.width = Math.round(w * dpr);
    frostCanvas.height = Math.round(h * dpr);

    const ctx = frostCanvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const rand = mulberry32(908172);
    ctx.lineCap = "round";

    const blAngles = [-1.28, -0.88, -0.52, -0.22];
    blAngles.forEach((ang, idx) => {
      drawBranch(ctx, 3 + idx * 5, h - 2, ang, 26 + rand() * 14, 3, rand, 0.36 - idx * 0.03);
    });

    const trAngles = [2.42, 2.02, 1.68, 2.78];
    trAngles.forEach((ang, idx) => {
      drawBranch(ctx, w - 3 - idx * 6, 4 + idx * 4, ang, 28 + rand() * 16, 3, rand, 0.4 - idx * 0.03);
    });
    drawBranch(ctx, w - 2, h - 4, -2.35, 24, 3, rand, 0.34);

    for (let i = 0; i < 240; i++) {
      const isRight = rand() > 0.38;
      const px = isRight ? w - Math.pow(rand(), 2.1) * 135 : Math.pow(rand(), 2.1) * 110;
      const py = isRight ? rand() * h : h - Math.pow(rand(), 1.8) * (h * 0.72);
      const r = 0.55 + rand() * 1.15;
      const alpha = 0.2 + rand() * 0.32;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(125, 179, 240, ${alpha.toFixed(3)})`;
      ctx.fill();
    }
  }

  let vw = window.innerWidth;
  let vh = window.innerHeight;
  const flakes = [];
  const ZONE_HEIGHT = 165;

  function resizeSnowCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    vw = window.innerWidth;
    vh = window.innerHeight;
    snowCanvas.width = Math.round(vw * dpr);
    snowCanvas.height = Math.round(vh * dpr);
    const ctx = snowCanvas.getContext("2d");
    if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function spawnFlake(randomY) {
    const cfg = SNOW_LEVELS[level] || SNOW_LEVELS[1];
    const dockRect = dockEl.getBoundingClientRect();
    const left = dockRect.width > 0 ? dockRect.left + 8 : vw * 0.25;
    const span = dockRect.width > 16 ? dockRect.width - 16 : vw * 0.5;
    const topBase = dockRect.width > 0 ? dockRect.top - ZONE_HEIGHT : vh - 260;
    const yStart = randomY ? topBase + Math.random() * (ZONE_HEIGHT - 12) : topBase - Math.random() * 25;

    return {
      x: left + Math.random() * span,
      y: yStart,
      r: 0.85 + Math.random() * 1.15,
      vy: (cfg.vyBase || 0.36) + Math.random() * (0.42 * (cfg.speedMul || 1)),
      vx: (Math.random() - 0.5) * 0.24 * (cfg.speedMul || 1),
      swayOffset: Math.random() * Math.PI * 2,
      baseAlpha: 0.48 + Math.random() * 0.36,
      alpha: 0.6,
      phase: "falling",
      holdTimer: 0,
      meltTimer: 0,
    };
  }

  function syncFlakePool() {
    const targetCount = (SNOW_LEVELS[level] || SNOW_LEVELS[0]).count;
    while (flakes.length < targetCount) {
      flakes.push(spawnFlake(true));
    }
    if (flakes.length > targetCount) {
      flakes.length = targetCount;
    }
  }

  // Interactive mouse snow-plow over the ridge (pushes snow sideways, never into the box)
  let lastMouseX = null;
  window.addEventListener("mousemove", (e) => {
    if (level === 0 || !snowHeights.length) return;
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
          // If swept past the left/right rock edge, hug and slide down the outer rock border
          spawnEdgeDrop(pushDir < 0 ? "left" : "right", dockRect.top + 8, dockRect);
        }
      }
      capNeedsRedraw = true;
    }
  }, { passive: true });

  // Build an evenodd clip path excluding the 24px rounded-rect interior of .input-dock-mono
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

  function animateSnow(now) {
    if (level === 0 || prefersReduced) return;
    const dt = Math.min(0.05, Math.max(0.008, (now - lastTs) / 1000));
    lastTs = now;
    tick += dt * 1.2;

    const ctx = snowCanvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, vw, vh);

    const dockRect = dockEl.getBoundingClientRect();
    const hasDock = dockRect.width > 0 && dockRect.height > 0;
    if (!hasDock) {
      rafId = requestAnimationFrame(animateSnow);
      return;
    }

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

    const zoneTop = dockRect.top - ZONE_HEIGHT;

    // Strictly clip so NO particle can ever draw inside the .input-dock-mono rock box
    clipOutsideRock(ctx, dockRect);

    for (let i = 0; i < flakes.length; i++) {
      const f = flakes[i];

      if (f.phase === "falling") {
        f.y += f.vy * (dt * 60);
        f.x += (f.vx + Math.sin(tick + f.swayOffset) * 0.16) * (dt * 60);

        const enterRatio = Math.max(0, Math.min(1, (f.y - zoneTop) / 28));
        f.alpha = f.baseAlpha * enterRatio;

        const targetY = getRidgeClientY(f.x, dockRect);
        if (f.y >= targetY) {
          f.y = targetY;
          f.phase = "resting";
          f.alpha = Math.min(0.88, f.baseAlpha + 0.12);
          f.holdTimer = level === 3 ? 0.5 + Math.random() * 0.5 : 0.95 + Math.random() * 1.05;
        } else if (f.x < dockRect.left - 8 || f.x > dockRect.right + 8 || f.y > dockRect.bottom) {
          Object.assign(f, spawnFlake(false));
          continue;
        }
      } else if (f.phase === "resting") {
        f.holdTimer -= dt;
        f.y = getRidgeClientY(f.x, dockRect);
        if (f.holdTimer <= 0) {
          f.phase = "melting";
          f.meltTimer = level === 3 ? 0.42 : 0.62;
          addSnowDepositAt(f.x, dockRect);
        }
      } else if (f.phase === "melting") {
        f.meltTimer -= dt;
        const maxMelt = level === 3 ? 0.42 : 0.62;
        f.y = getRidgeClientY(f.x, dockRect) + (maxMelt - Math.max(0, f.meltTimer)) * 0.8;
        f.alpha = Math.max(0, f.baseAlpha * (f.meltTimer / maxMelt));
        if (f.meltTimer <= 0) {
          Object.assign(f, spawnFlake(false));
          continue;
        }
      }

      if (f.alpha > 0.02) {
        ctx.beginPath();
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(147, 197, 253, ${f.alpha.toFixed(3)})`;
        ctx.fill();
      }
    }

    // Ultra-fine wisps hugging the exact rounded border contour on the way down
    for (let k = edgeDrops.length - 1; k >= 0; k--) {
      const d = edgeDrops[k];
      d.vy = Math.min(1.0, d.vy + 0.018 * (dt * 60));
      d.y += d.vy * (dt * 60);
      if (d.y <= dockRect.bottom - 6) {
        d.x = getOuterRockEdgeX(d.side, d.y, dockRect);
      }
      d.life -= dt * (d.y > dockRect.bottom - 14 ? 2.4 : 0.45);
      if (d.life <= 0 || d.y > dockRect.bottom + 20) {
        edgeDrops.splice(k, 1);
        continue;
      }
      ctx.beginPath();
      ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(147, 197, 253, ${(d.alpha * d.life).toFixed(3)})`;
      ctx.fill();
    }

    ctx.restore();
    if (!document.hidden && !document.body.classList.contains("rdm-v2-active")) {
      rafId = requestAnimationFrame(animateSnow);
    } else {
      rafId = null;
    }
  }

  function applyState() {
    const isOff = level === 0;
    document.body.classList.toggle("winter-frost-off", isOff);
    if (toggleBtn) {
      toggleBtn.classList.toggle("active", !isOff);
      toggleBtn.title = `${(SNOW_LEVELS[level] || SNOW_LEVELS[0]).label} — Bấm để chuyển mức`;
    }
    if (levelBadge) {
      levelBadge.textContent = isOff ? "" : String(level);
    }
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (!isOff) {
      resizeSnowCap();
      drawSnowCap();
      drawFrostCrystals();
      syncFlakePool();
      if (!prefersReduced) {
        lastTs = performance.now();
        rafId = requestAnimationFrame(animateSnow);
      }
    } else {
      flakes.length = 0;
      edgeDrops.length = 0;
      const ctx = snowCanvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, vw, vh);
    }
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      level = (level + 1) % 4;
      try { localStorage.setItem(STORAGE_KEY, String(level)); } catch (_) {}
      applyState();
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

  window.addEventListener("resize", () => {
    resizeSnowCanvas();
    if (level > 0) {
      resizeSnowCap();
      drawSnowCap();
      drawFrostCrystals();
    }
  });

  function syncSnowVisibility() {
    if (level === 0 || prefersReduced) return;
    const paused = document.hidden || document.body.classList.contains("rdm-v2-active");
    if (paused) {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      const ctx = snowCanvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, vw, vh);
    } else if (!rafId) {
      lastTs = performance.now();
      rafId = requestAnimationFrame(animateSnow);
    }
  }
  document.addEventListener("visibilitychange", syncSnowVisibility);
  if (typeof MutationObserver !== "undefined" && document.body) {
    new MutationObserver(syncSnowVisibility).observe(document.body, { attributes: true, attributeFilter: ["class"] });
  }
  resizeSnowCanvas();
  applyState();
})();
