/**
 * Antigravity Interactive Background for ResearchDesk (web)
 * Ported directly from antigravity-basic.html
 * - Upward floating geometric particles (Circle, Square, Triangle)
 * - Mouse repulsion / physics interaction
 * - Zero impact on UI events (pointer-events: none)
 */

(function () {
  const canvas = document.getElementById('antigravity-bg');
  if (!canvas) return;

  const ctx = canvas.getContext('2d');
  let width, height;

  const isCompactScreen = () => window.innerWidth <= 768;

  const config = {
    particleCount: isCompactScreen() ? 28 : 65,
    speedFactor: 0.8,
    // Google Palette from antigravity-basic.html
    colors: ['#EA4335', '#FBBC05', '#34A853', '#4285F4', '#E8F0FE', '#DADCE0'],
    shape: 'mixed', // circle, square, triangle, mixed
    gravity: -0.05, // Upward antigravity flow
    interactionRadius: 150,
    friction: 0.98
  };

  // High DPI scaling (capped on mobile/tablet so GPU budget stays free for Agent animations)
  function resize() {
    const maxDpr = isCompactScreen() ? 1.5 : 2;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    width = window.innerWidth;
    height = window.innerHeight;

    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function getVisibleHeight() {
    const vvH = window.visualViewport && window.visualViewport.height > 180
      ? window.visualViewport.height
      : height;
    return Math.min(height, vvH);
  }

  window.addEventListener('resize', () => {
    resize();
    syncBgLoop();
  });
  resize();

  class Particle {
    constructor() {
      this.init(true);
    }

    init(randomY = false) {
      const visH = getVisibleHeight();
      this.x = Math.random() * width;
      // If randomY is true, scatter across visible screen (initial load)
      // Otherwise spawn right below visible area (including right above mobile keyboard)
      this.y = randomY ? Math.random() * visH : visH + 30;

      this.size = Math.random() * 14 + 6;
      this.targetSize = this.size;

      // Random initial velocity
      this.vx = (Math.random() - 0.5) * 2 * config.speedFactor;
      this.vy = (Math.random() - 0.5) * 2 * config.speedFactor;

      // Inherent upward bias
      if (config.gravity < 0) {
        this.vy -= Math.random() * 1 * Math.abs(config.gravity);
      } else {
        this.y = randomY ? Math.random() * visH : -40;
      }

      this.color = config.colors[Math.floor(Math.random() * config.colors.length)];
      this.rotation = Math.random() * Math.PI * 2;
      this.rotationSpeed = (Math.random() - 0.5) * 0.05;

      // 0 = Circle, 1 = Square, 2 = Triangle
      this.type = this.getShapeType();

      // 3D depth factor (0.5 to 1.5)
      this.depth = Math.random() * 1 + 0.5;
    }

    getShapeType() {
      if (config.shape === 'circle') return 0;
      if (config.shape === 'square') return 1;
      if (config.shape === 'triangle') return 2;
      return Math.floor(Math.random() * 3);
    }

    update(mouseX, mouseY) {
      const visH = getVisibleHeight();
      // Apply gravity/antigravity
      this.vy += config.gravity * 0.05 * this.depth;

      // Movement
      this.x += this.vx * this.depth;
      this.y += this.vy * this.depth;
      this.rotation += this.rotationSpeed;

      // Mouse Interaction (Repel)
      const dx = this.x - mouseX;
      const dy = this.y - mouseY;
      const dist = Math.sqrt(dx * dx + dy * dy);

      if (dist < config.interactionRadius) {
        const force = (config.interactionRadius - dist) / config.interactionRadius;
        const angle = Math.atan2(dy, dx);
        const push = force * 4;

        this.vx += Math.cos(angle) * push;
        this.vy += Math.sin(angle) * push;
      }

      // Friction
      this.vx *= config.friction;
      this.vy *= config.friction;

      // Side bounds wrap-around
      if (this.x < -50) this.x = width + 50;
      if (this.x > width + 50) this.x = -50;

      // Vertical reset (uses active visible height so shapes stay lively above mobile keyboard)
      if (config.gravity < 0) {
        if (this.y < -60) this.init(false);
      } else {
        if (this.y > visH + 60) this.init(false);
      }
    }

    draw() {
      const dark = document.documentElement.getAttribute('data-theme') === 'dark' ||
        (document.body && document.body.classList.contains('dark'));
      const darkColorMap = {
        '#EA4335': '#F87171',
        '#FBBC05': '#FBBF24',
        '#34A853': '#34D399',
        '#4285F4': '#60A5FA',
        '#E8F0FE': '#64748B',
        '#DADCE0': '#94A3B8',
      };
      ctx.save();
      ctx.translate(this.x, this.y);
      ctx.rotate(this.rotation);
      ctx.fillStyle = dark ? (darkColorMap[this.color] || '#60A5FA') : this.color;

      // Pleasant contrast on welcome & reading screens with soft central attenuation so prose stays crisp
      let baseAlpha = dark
        ? ((this.color === '#E8F0FE' || this.color === '#DADCE0') ? 0.46 : 0.62)
        : ((this.color === '#E8F0FE' || this.color === '#DADCE0') ? 0.85 : 0.72);
      const isReading = Boolean(document.body && document.body.classList.contains('reading-mode'));
      const cx = width * 0.5;
      const cy = getVisibleHeight() * (isReading ? 0.48 : 0.4);
      const nx = (this.x - cx) / Math.max(240, width * (isReading ? 0.28 : 0.22));
      const ny = (this.y - cy) / Math.max(130, getVisibleHeight() * (isReading ? 0.34 : 0.19));
      const centerDist = Math.sqrt(nx * nx + ny * ny);
      if (centerDist < 1.0) {
        baseAlpha *= Math.max(isReading ? 0.42 : 0.34, (centerDist / 1.0) * 0.88);
      }
      ctx.globalAlpha = baseAlpha;

      // Subtle shadow for depth (skip expensive canvas shadow blur on compact mobile GPUs)
      if (!isCompactScreen()) {
        ctx.shadowColor = 'rgba(0, 0, 0, 0.05)';
        ctx.shadowBlur = 8 * this.depth;
        ctx.shadowOffsetX = 3;
        ctx.shadowOffsetY = 3;
      }

      const scaleMul = isCompactScreen() ? 0.72 : 1;
      const s = this.size * this.depth * scaleMul;

      ctx.beginPath();
      if (this.type === 0) {
        ctx.arc(0, 0, s / 2, 0, Math.PI * 2);
      } else if (this.type === 1) {
        ctx.rect(-s / 2, -s / 2, s, s);
      } else if (this.type === 2) {
        ctx.moveTo(0, -s / 2);
        ctx.lineTo(s / 2, s / 2);
        ctx.lineTo(-s / 2, s / 2);
        ctx.closePath();
      } else {
        ctx.rect(-s / 2, -s / 2, s, s);
      }

      ctx.fill();
      ctx.restore();
    }
  }

  const particles = [];
  for (let i = 0; i < config.particleCount; i++) {
    particles.push(new Particle());
  }

  let mouseX = -1000;
  let mouseY = -1000;

  window.addEventListener('mousemove', (e) => {
    mouseX = e.clientX;
    mouseY = e.clientY;
  });

  window.addEventListener('mouseleave', () => {
    mouseX = -1000;
    mouseY = -1000;
  });

  // Touch support for mobile/touch screens
  window.addEventListener('touchmove', (e) => {
    if (e.touches && e.touches.length > 0) {
      mouseX = e.touches[0].clientX;
      mouseY = e.touches[0].clientY;
    }
  }, { passive: true });

  window.addEventListener('touchend', () => {
    mouseX = -1000;
    mouseY = -1000;
  });

  let rafId = 0;
  function shouldAnimateBg() {
    if (document.hidden) return false;
    const cls = document.body && document.body.classList;
    if (cls && (
      cls.contains('antigravity-bg-off') ||
      cls.contains('rdm-v2-active') ||
      cls.contains('view-theatre') ||
      cls.contains('view-motion') ||
      cls.contains('rd-busy-run') ||
      cls.contains('rd-busy-upload')
    )) {
      return false;
    }
    return true;
  }

  function animate() {
    rafId = 0;
    if (!shouldAnimateBg()) return;
    ctx.clearRect(0, 0, width, height);

    for (let i = 0; i < particles.length; i++) {
      particles[i].update(mouseX, mouseY);
      particles[i].draw();
    }

    rafId = requestAnimationFrame(animate);
  }

  function syncBgLoop() {
    if (shouldAnimateBg()) {
      if (!rafId) rafId = requestAnimationFrame(animate);
    } else if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
      ctx.clearRect(0, 0, width, height);
    }
  }

  if (window.visualViewport) {
    window.visualViewport.addEventListener('resize', () => {
      const visH = getVisibleHeight();
      for (let i = 0; i < particles.length; i++) {
        if (particles[i].y > visH + 45) {
          particles[i].y = Math.random() * visH;
        }
      }
      syncBgLoop();
    });
  }

  try {
    if (localStorage.getItem('researchdesk_antigravity_bg') === 'off' && document.body) {
      document.body.classList.add('antigravity-bg-off');
    }
  } catch (_) {}

  document.addEventListener('visibilitychange', syncBgLoop);
  window.addEventListener('researchdesk:bgmotionchange', syncBgLoop);
  window.addEventListener('researchdesk:themechange', syncBgLoop);
  if (typeof MutationObserver !== 'undefined' && document.body) {
    new MutationObserver(syncBgLoop).observe(document.body, { attributes: true, attributeFilter: ['class'] });
  }
  syncBgLoop();
})();

