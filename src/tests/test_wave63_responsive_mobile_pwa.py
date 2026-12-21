# -*- coding: utf-8 -*-
"""
Wave 63 Verification Suite:
  - Multi-device Responsive & Mobile PWA contracts (Desktop, iPad/Tablet, Phone iOS/Android)
  - Dynamic viewport (`100dvh` / `--vvh`), safe-area insets, slide-over drawers, native bottom-sheet settings
  - Touch 1-finger pan + 2-finger pinch-to-zoom on Agent Motion S-Curve stage, 3-mode mobile PDF Theatre switcher
  - PWA manifest served cleanly under `/assets/manifest.webmanifest` with HTTP 200
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from api import app as api_module

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "src" / "web"


def test_wave63_pwa_manifest_valid_and_served_without_auth():
    manifest_path = WEB_DIR / "assets" / "manifest.webmanifest"
    assert manifest_path.exists(), "Missing PWA manifest.webmanifest"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("short_name") == "ResearchDesk"
    assert manifest.get("display") == "standalone"
    assert manifest.get("icons"), "PWA manifest must define app icons"

    client = TestClient(api_module.app)
    res = client.get("/assets/manifest.webmanifest")
    assert res.status_code == 200
    assert res.json().get("short_name") == "ResearchDesk"


def test_wave63_html_css_js_responsive_and_touch_animation_contracts():
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    style_css = (WEB_DIR / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    motion_css = (WEB_DIR / "assets" / "css" / "agent-motion.css").read_text(encoding="utf-8")
    v2_css = (WEB_DIR / "assets" / "css" / "motion-workspace.css").read_text(encoding="utf-8")
    motion_js = (WEB_DIR / "assets" / "js" / "agent-motion.js").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    # 1. HTML PWA + Safe-Area Viewport + Mobile Shell Hooks + Cache-Buster
    assert "viewport-fit=cover" in index_html
    assert "interactive-widget=resizes-content" in index_html
    assert 'rel="manifest"' in index_html
    assert 'name="apple-mobile-web-app-capable"' in index_html
    assert 'id="mobileDrawerBackdrop"' in index_html
    assert 'id="mobileSheetBackdrop"' in index_html
    assert 'id="mobileSidebarCloseBtn"' in index_html
    assert 'id="mobileTopbarBrand"' in index_html
    assert 'id="theatreMobilePaneBar"' in index_html
    for asset in ("style.css", "agent-motion.css", "motion-workspace.css", "agent-motion.js", "app.js"):
        assert re.search(rf"{re.escape(asset)}\?v=202612\d+_wave(?:6[3-9]|[7-9]\d)", index_html), f"Missing wave63+ cache-buster for {asset}"

    # 2. Core Responsive CSS (100dvh, --vvh, --vvt, safe areas, drawers, bottom sheet, iOS no-zoom)
    for token in (
        "100dvh",
        "var(--vvh, 100dvh)",
        "var(--vvt, 0px)",
        "mobile-keyboard-open",
        "env(safe-area-inset-bottom)",
        "@media (max-width: 1024px)",
        "@media (max-width: 768px)",
        ".mobile-drawer-backdrop.visible",
        "font-size: 16px !important",
    ):
        assert token in style_css, f"Missing responsive token in style.css: {token}"

    # 3. Agent Motion & V2 Workspace Responsive Animation CSS
    for token in (
        "height: 100dvh;",
        "touch-action: none;",
        ".theatre-mobile-pane-bar",
        '[data-mobile-pane="pdf"]',
        '[data-mobile-pane="report"]',
        '[data-mobile-pane="split"]',
    ):
        assert token in motion_css, f"Missing responsive animation token in agent-motion.css: {token}"

    assert "height:var(--vvh, 100dvh)" in v2_css
    assert "touch-action:none" in v2_css
    assert "env(safe-area-inset-bottom)" in v2_css

    # 4. Touch Pan + 2-Finger Pinch-to-Zoom + Mobile Theatre Switcher in agent-motion.js
    for token in (
        "getPinchMetrics",
        "activePointers",
        "orientationchange",
        "theatreMobilePaneBar",
        "setMobileTheatrePane",
    ):
        assert token in motion_js, f"Missing touch/responsive animation logic in agent-motion.js: {token}"

    # 5. Mobile Drawers, Bottom Sheet, VisualViewport Keyboard Sync in app.js
    for token in (
        "function isCompactViewport()",
        "function syncMobileDrawerBackdrop()",
        "window.visualViewport",
        'setProperty("--vvh"',
        "mobileDrawerBackdrop",
    ):
        assert token in app_js, f"Missing mobile UX wiring in app.js: {token}"


def test_wave66_four_seasons_and_dark_light_theme_contracts():
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    style_css = (WEB_DIR / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    motion_css = (WEB_DIR / "assets" / "css" / "agent-motion.css").read_text(encoding="utf-8")
    v2_css = (WEB_DIR / "assets" / "css" / "motion-workspace.css").read_text(encoding="utf-8")
    season_js = (WEB_DIR / "assets" / "js" / "winter-frost.js").read_text(encoding="utf-8")

    # 1. Theme toggle buttons, anti-flash script, and 4-season selector in HTML
    for token in (
        'id="themeToggleBtn"',
        'id="rdmThemeToggleBtn"',
        'id="seasonThemePopover"',
        'data-season="winter"',
        'data-season="spring"',
        'data-season="autumn"',
        'data-season="rain"',
        'data-theme-choice="light"',
        'data-theme-choice="dark"',
        'data-bg-motion="on"',
        'data-bg-motion="off"',
        "researchdesk_color_theme",
    ):
        assert token in index_html, f"Missing Wave 66 HTML token: {token}"

    # 2. All 4 season engines & theme API present in winter-frost.js
    for token in (
        "drawPeachPetal",
        "drawPeachBlossom",
        "drawMapleLeaf",
        "drawGoldenLeaf",
        "spawnRainSplash",
        "applyColorTheme",
        "ResearchDeskAtmosphere",
    ):
        assert token in season_js, f"Missing Wave 66 seasonal/theme engine token: {token}"

    # 3. Dark mode & seasonal aura rules across all 3 stylesheets
    assert '[data-theme="dark"]' in style_css
    assert 'body[data-season="spring"]' in style_css
    assert 'body[data-season="autumn"]' in style_css
    assert 'body[data-season="rain"]' in style_css
    assert '[data-theme="dark"] #agentMotionView' in motion_css
    assert '[data-theme="dark"] #rdMotionWorkspace' in v2_css


def test_wave68_brand_logo_clean_config_and_cloud_modes(monkeypatch):
    logo_path = WEB_DIR / "assets" / "icons" / "researchdesk-logo.svg"
    assert logo_path.exists(), "Missing bespoke researchdesk-logo.svg"
    assert "<svg" in logo_path.read_text(encoding="utf-8")

    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    style_css = (WEB_DIR / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    # 1. Bespoke logo wired across HTML & manifest, old medicine icon replaced
    assert "researchdesk-logo.svg" in index_html
    assert "medicine-icon-svgrepo-com.svg" not in index_html

    # 2. Top-level portal & full-screen mobile config + cloud-server-mode preset rules
    assert "document.body.appendChild(agentMatrixPopover)" in app_js
    assert "applyCloudServerModeUI" in app_js
    assert "cloud-server-mode" in style_css
    assert "mobileConfigSlideUp" in style_css

    # 3. Backend /api/config & /api/config/agents/auto-select return optimal Hybrid on Modal serverless
    monkeypatch.setenv("MODAL_SERVERLESS_MODE", "true")
    monkeypatch.setattr(api_module.auth, "AUTH_ADMIN_TOKEN", "test-wave68-admin")

    client = TestClient(api_module.app)
    logo_res = client.get("/assets/icons/researchdesk-logo.svg")
    assert logo_res.status_code == 200
    assert "image/svg+xml" in logo_res.headers.get("content-type", "")

    auth_headers = {"X-Admin-Token": "test-wave68-admin"}
    cfg_res = client.get("/api/config", headers=auth_headers)
    assert cfg_res.status_code == 200
    assert cfg_res.json().get("cloud_server_mode") is True

    auto_res = client.post("/api/config/agents/auto-select", json={}, headers=auth_headers)
    assert auto_res.status_code == 200
    body = auto_res.json()
    assert body.get("strategy") == "modal_hybrid_optimal"
    assert all(v == "hybrid" for v in (body.get("agent_modes") or {}).values())


def test_wave69_interactive_showcase_demo_zero_cost_and_pdf_bboxes(monkeypatch, tmp_path):
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    style_css = (WEB_DIR / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    # 1. Frontend Demo CTA & Banner wiring
    for token in ('id="launchShowcaseDemoBtn"', 'id="seedLiveSamplePdfBtn"'):
        assert token in index_html, f"Missing Wave 69 HTML token: {token}"
    assert ".showcase-demo-banner" in style_css
    assert "launchInteractiveShowcaseDemo" in app_js
    assert "seedLiveSamplePdf" in app_js

    # 2. Backend Read-Only Showcase API ($0 GPU, 0 API calls) & Real 3-page PDF Serving
    monkeypatch.setattr(api_module.auth, "AUTH_ADMIN_TOKEN", "test-wave69-admin")
    auth_headers = {"X-Admin-Token": "test-wave69-admin"}
    client = TestClient(api_module.app)

    res = client.get("/api/demo/showcase", headers=auth_headers)
    assert res.status_code == 200
    payload = res.json()
    assert payload.get("zero_cost") is True
    doc = payload["document"]
    run = payload["run"]
    assert doc["id"] == "demo_vaswani_2017"
    assert doc["page_count"] == 3
    assert len(doc["sha256"]) == 64

    # All 5 evidence items have verified tight normalized bounding boxes in [0, 1]
    ev_list = run["evidence"]
    assert len(ev_list) == 5
    for ev in ev_list:
        assert ev["region_verified"] is True
        assert ev["document_sha256"] == doc["sha256"]
        x0, y0, x1, y1 = ev["normalized_bbox"]
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0
        assert (y1 - y0) < 0.25, f"Showcase bbox too tall: {ev['evidence_id']} -> {ev['normalized_bbox']}"

    # 18 ordered motion events ready for Agent Motion Studio & PDF Theatre replay
    events = run["live_progress"]["motion_events"]
    assert len(events) == 18
    assert [e["sequence"] for e in events] == list(range(1, 19))

    # Demo PDF served directly via /api/documents/{doc_id}/file without requiring DB seeding
    pdf_res = client.get(f"/api/documents/{doc['id']}/file?sha256={doc['sha256']}", headers=auth_headers)
    assert pdf_res.status_code == 200
    assert pdf_res.headers.get("content-type", "").startswith("application/pdf")
    assert pdf_res.content[:4] == b"%PDF"


def test_wave70_visitor_workspace_isolation_and_6layer_antispam(monkeypatch, research_db):
    from api import auth, quota
    from core.config import settings

    quota.reset_anti_spam_memory()
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", False)
    monkeypatch.setattr(auth, "AUTH_SECRET_PASSWORD", "")
    monkeypatch.setattr(auth, "AUTH_PUBLIC_DEMO_MODE", True)
    monkeypatch.setattr(auth, "AUTH_ADMIN_TOKEN", "wave70-admin-secret")
    monkeypatch.setattr(auth, "_sessions", {})
    monkeypatch.setattr(settings, "APP_PUBLIC_DEMO_MODE", True)
    monkeypatch.setattr(settings, "APP_ADMIN_TOKEN", "wave70-admin-secret")
    monkeypatch.setattr(settings, "FREE_DAILY_QUERY_LIMIT", 2)
    monkeypatch.setattr(settings, "FREE_DAILY_FALLBACK_LIMIT", 1)
    monkeypatch.setattr(settings, "FREE_DAILY_SUBNET_MULTIPLIER", 2)
    monkeypatch.setattr(settings, "FREE_DAILY_WARMUP_LIMIT", 2)
    monkeypatch.setattr(settings, "GLOBAL_DAILY_QUERY_LIMIT", 20)
    monkeypatch.setattr(settings, "GLOBAL_DAILY_FALLBACK_LIMIT", 5)
    monkeypatch.setattr(settings, "ANTI_SPAM_BURST_PER_MIN", 5)
    monkeypatch.setattr(settings, "ANTI_SPAM_WARMUP_COOLDOWN_S", 60)
    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "https://user--research-assist-specialistgateway-web.modal.run")
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")

    # 1. Anonymous visitor workspace isolation (no login screen required)
    client_a = TestClient(api_module.app, base_url="https://demo.modal.run")
    client_b = TestClient(api_module.app, base_url="https://demo.modal.run")

    # Both visitors visit the page -> each automatically receives a distinct HMAC-signed cookie
    ra_init = client_a.get("/api/sessions")
    rb_init = client_b.get("/api/sessions")
    assert ra_init.status_code == 200 and rb_init.status_code == 200
    vid_a = auth.verify_visitor_cookie(client_a.cookies.get(auth._VISITOR_COOKIE))
    vid_b = auth.verify_visitor_cookie(client_b.cookies.get(auth._VISITOR_COOKIE))
    assert vid_a and vid_b and vid_a != vid_b
    assert auth.verify_visitor_cookie(f"{vid_a}.deadbeefdeadbeef") is None

    # Save private run & private document for Visitor A + shared document
    research_db.save_run(run_id="run_priv_a", question="Private question A", status="completed", session_id="sess_priv_a", owner_id=vid_a)
    research_db.save_document(doc_id="doc_priv_a", name="secret_a.pdf", path="secret_a.pdf", size=123, owner_id=vid_a)
    research_db.save_document(doc_id="doc_shared_1", name="shared_paper.pdf", path="shared.pdf", size=456, owner_id="shared")

    # Visitor A sees own session, own run, own PDF + shared PDF
    assert [s["id"] for s in client_a.get("/api/sessions").json()["sessions"]] == ["sess_priv_a"]
    assert client_a.get("/api/runs/run_priv_a").status_code == 200
    doc_ids_a = {d["id"] for d in client_a.get("/api/documents").json()["documents"]}
    assert {"doc_priv_a", "doc_shared_1"} <= doc_ids_a

    # Visitor B CANNOT see Visitor A's session, run, or private PDF (only shared PDF!)
    assert client_b.get("/api/sessions").json()["sessions"] == []
    assert client_b.get("/api/sessions/sess_priv_a").status_code == 404
    assert client_b.get("/api/runs/run_priv_a").status_code == 404
    doc_ids_b = {d["id"] for d in client_b.get("/api/documents").json()["documents"]}
    assert "doc_priv_a" not in doc_ids_b
    assert "doc_shared_1" in doc_ids_b

    # 2. 6-Layer Anti-Spam & GPU Drain Protection
    class _StubRun:
        def __init__(self, idx: int):
            self.record = {"id": f"run_s_{idx}", "status": "completed", "question": "Q", "reasoning_trace": []}

    run_counter = {"n": 0}
    async def fake_start(req_obj, **kw):
        run_counter["n"] += 1
        return _StubRun(run_counter["n"])

    monkeypatch.setattr(api_module.research_runs, "start", fake_start)

    # 2a. Switching Wi-Fi IP -> 4G IP while keeping same device fingerprint STILL enforces quota & hard fallback cap!
    dev_hdr = {"X-Device-Id": "dev_11223344aabbccdd_010203040506"}
    q1 = client_b.post("/api/runs", json={"query": "Unique Q1"}, headers={**dev_hdr, "X-Forwarded-For": "198.51.100.11"})
    assert q1.status_code == 200 and q1.json()["quota_mode"] == "server_pool"
    q2 = client_b.post("/api/runs", json={"query": "Unique Q2"}, headers={**dev_hdr, "X-Forwarded-For": "203.0.113.77"})
    assert q2.status_code == 200 and q2.json()["quota_mode"] == "server_pool"
    # 3rd query -> 1 allowed Qwen3-32B fallback
    q3 = client_b.post("/api/runs", json={"query": "Unique Q3"}, headers={**dev_hdr, "X-Forwarded-For": "192.0.2.55"})
    assert q3.status_code == 200 and q3.json()["quota_mode"] == "qwen_fallback"
    # 4th query -> HARD BLOCKED (429) — fixes infinite GPU fallback drain!
    q4 = client_b.post("/api/runs", json={"query": "Unique Q4"}, headers={**dev_hdr, "X-Forwarded-For": "198.51.100.99"})
    assert q4.status_code == 429

    # 2b. Duplicate identical question within 15s is blocked cleanly
    quota.reset_anti_spam_memory()
    dup_hdr = {"X-Forwarded-For": "198.51.100.201"}
    d1 = client_a.post("/api/runs", json={"query": "Spam duplicate test"}, headers=dup_hdr)
    assert d1.status_code == 200
    d2 = client_a.post("/api/runs", json={"query": "Spam duplicate test"}, headers=dup_hdr)
    assert d2.status_code == 429

    # 2c. IPv6 /64 network rotation hits subnet cap (2 * 2 = 4 per /64 subnet)
    quota.reset_anti_spam_memory()
    for i in range(4):
        c_rot = TestClient(api_module.app, base_url="https://demo.modal.run")
        r_ok = c_rot.post("/api/runs", json={"query": f"IPv6 query {i}"}, headers={"X-Forwarded-For": f"2001:db8:cafe:1::{i + 1}"})
        assert r_ok.status_code == 200
    c_rot5 = TestClient(api_module.app, base_url="https://demo.modal.run")
    r_sub_block = c_rot5.post("/api/runs", json={"query": "IPv6 query 5"}, headers={"X-Forwarded-For": "2001:db8:cafe:1::99"})
    assert r_sub_block.status_code == 429

    # 2d. /api/remote/warmup cooldown blocks keep-alive spam loop
    quota.reset_anti_spam_memory()
    import httpx
    class _FakeResp:
        status_code = 200
        def json(self):
            return {"status": "online", "active_mode": "hybrid"}
        text = '{"status":"online"}'
    async def fake_get(*a, **kw):
        return _FakeResp()
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    w1 = client_a.post("/api/remote/warmup", headers={"X-Forwarded-For": "198.51.100.250"})
    assert w1.status_code == 200
    w2 = client_b.post("/api/remote/warmup", headers={"X-Forwarded-For": "203.0.113.250"})
    assert w2.status_code == 429 and int(w2.headers.get("retry-after", "0")) > 0

    # 3. Modal short label configured in modal_web.py
    modal_web_src = (REPO_ROOT / "modal_deploy" / "modal_web.py").read_text(encoding="utf-8")
    assert 'label=os.getenv("MODAL_WEB_LABEL", "researchdesk")' in modal_web_src


def test_wave71_dark_mode_bg_particles_and_pdf_selection():
    """Wave 71: Dark Mode readability, floating bg particles in reading mode, translucent PDF selection, and clean markdown headings."""
    style_css = (WEB_DIR / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    motion_css = (WEB_DIR / "assets" / "css" / "agent-motion.css").read_text(encoding="utf-8")
    bg_js = (WEB_DIR / "assets" / "js" / "antigravity-bg.js").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    frost_js = (WEB_DIR / "assets" / "js" / "winter-frost.js").read_text(encoding="utf-8")

    # 1. Dark Mode answer surface, thinking controls, citations, sidebar search & topbar badge
    assert '[data-theme="dark"] .chatbot-answer-container' in style_css
    assert '[data-theme="dark"] .citation-pill-mono' in style_css
    assert '[data-theme="dark"] .doc-search-input' in style_css
    assert '[data-theme="dark"] .thinking-timer' in style_css
    assert '[data-theme="dark"] .thinking-motion-btn' in motion_css
    assert '[data-theme="dark"] .view-switch-step-badge' in motion_css

    # 2. Antigravity floating background particles stay active in reading-mode (only stopped by antigravity-bg-off / full motion views)
    should_anim_section = bg_js[bg_js.index("function shouldAnimateBg()"):bg_js.index("function animate()")]
    assert "reading-mode" not in should_anim_section
    assert "antigravity-bg-off" in should_anim_section
    assert "researchdesk:bgmotionchange" in bg_js
    assert "researchdesk:bgmotionchange" in frost_js
    assert '[data-theme="dark"] .chat-canvas.reading-mode .message-feed,\nbody.dark .chat-canvas.reading-mode .message-feed {\n  background: transparent;\n}' in style_css

    # 3. PDF textLayer selection uses soft translucent highlight + multiply blend instead of opaque AccentColor blue bar
    assert ".pdf-text-layer ::selection" in style_css
    assert "rgba(59, 130, 246, 0.22)" in style_css
    assert ".pdf-text-layer br::selection" in style_css

    # 4. Markdown heading separator regex never splits `##` / `###` into a stray `#`
    assert "html.replace(/([^\\n#])\\s*(#{1,4}\\s+[^\\n]+)/g" in app_js

    # 5. Seasonal falling animation honors explicit user intensity (Tắt/Nhẹ/Vừa/Mạnh) even when OS reports prefers-reduced-motion
    assert "if (level === 0 || prefersReduced)" not in frost_js
    assert "if (!prefersReduced && !isSeasonPausedByView())" not in frost_js
    assert "if (!isSeasonPausedByView())" in frost_js
    assert "winter-frost.js?v=20261219_wave72_seasonal_falling_fix" in (WEB_DIR / "index.html").read_text(encoding="utf-8")


