# -*- coding: utf-8 -*-
"""
Wave 31 Verification Suite:
  - Inline real-time Multi-Agent Motion Stage directly inside the left Research tab
  - Synchronized Live PDF Theatre Overlay on the right PDF viewer (`live_progress` + Wave 21 bbox/ribbon)
  - Gói B action humanization (`workflow_plan_selected`, `peer_handoff_executed`, `answerability_gate_blocked`)
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "src" / "web"


def test_wave31_inline_live_motion_and_pdf_theatre_contracts():
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    motion_js = (WEB_DIR / "assets" / "js" / "agent-motion.js").read_text(encoding="utf-8")
    motion_css = (WEB_DIR / "assets" / "css" / "agent-motion.css").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    # 1. Cache-buster bumped cleanly to wave31+
    assert re.search(r"agent-motion\.css\?v=202612\d+_wave(?:3[1-9]|[4-9]\d|\d{3,})", index_html)
    assert re.search(r"agent-motion\.js\?v=202612\d+_wave(?:3[1-9]|[4-9]\d|\d{3,})", index_html)
    assert re.search(r"app\.js\?v=202612\d+_wave(?:3[1-9]|[4-9]\d|\d{3,})", index_html)

    # 2. Inline stage & synchronized PDF theatre APIs wired end-to-end
    assert "function createInlineLiveMotionStage(" in motion_js
    assert "createInlineLiveMotionStage," in motion_js
    assert "function paintEvidenceOnPdf(" in motion_js
    assert "function startLivePatrol(" in motion_js
    assert "async function playStep(" in motion_js
    assert "clearLiveOverlays" in motion_js

    assert "function ensureInlineLiveStage(" in app_js
    assert "inlineStage.onLiveRunStart(" in app_js
    assert "liveInlineStage.onLiveRunUpdate(" in app_js
    assert "completedStage.loadCompletedRun(" in app_js
    assert "pdfAgentOverlay.playStep(" in app_js
    assert "computeExactHighlightRects: computeExactHighlightRectsForTheatre" in app_js
    # Both viewers now consume the same measured rectangles, without DOM re-parsing.
    assert '"pdf-text-highlight-ribbon"' in app_js
    assert "const match = computeExactHighlightRectsForTheatre(" in app_js

    # 3. CSS visual styles for inline stage + PDF scanbeam & live extract ribbons
    for cls in (
        ".inline-live-stage",
        ".ils-spoke-flow",
        ".ils-handoff-arc",
        ".ils-cursor",
        ".pdf-live-theatre-layer",
        ".pdf-live-scanbeam",
        ".pdf-live-extract-ribbon",
        ".pdf-live-extract-tag",
    ):
        assert cls in motion_css, f"Missing Wave 31 CSS class: {cls}"


def test_wave31_node_runtime_exports_and_goi_b_storyboard():
    script_path = (WEB_DIR / "assets" / "js" / "agent-motion.js").as_posix()
    node_code = f"""
const mod = require({json.dumps(script_path)});
if (typeof mod.createInlineLiveMotionStage !== 'function') throw new Error('missing createInlineLiveMotionStage');
if (typeof mod.createPdfAgentOverlay !== 'function') throw new Error('missing createPdfAgentOverlay');

// Node-safe instantiation checks (no DOM)
const stage = mod.createInlineLiveMotionStage(null, {{}});
stage.onLiveRunStart({{ id: 'r1' }}, {{}});
stage.destroy();

const overlay = mod.createPdfAgentOverlay({{}});
if (typeof overlay.playStep !== 'function') throw new Error('missing overlay.playStep');
if (typeof overlay.clearLiveOverlays !== 'function') throw new Error('missing overlay.clearLiveOverlays');
if (typeof overlay.markLiveOverlaysVerified !== 'function') throw new Error('missing overlay.markLiveOverlaysVerified');

// Verify Gói B actions compile cleanly into storyboard steps
const sb = mod.compileRunToStoryboard({{
  id: 'run_wave31_goi_b',
  status: 'completed',
  question: 'So sánh độ chính xác và giá EUR',
  reasoning_trace: [
    {{ agent: 'supervisor', action: 'workflow_plan_selected', details: {{ strategy: 'single_fact_attached' }} }},
    {{ agent: 'retrieval', action: 'gpu_finetune_retrieval_completed', page_no: 1 }},
    {{ agent: 'fact_checker', action: 'answerability_gate_blocked', details: {{ missing_attributes: ['price_cost'] }} }},
    {{ agent: 'fact_checker', action: 'peer_handoff_executed', sender: 'fact_checker', recipient: 'retrieval', reason: 'missing_attribute' }},
    {{ agent: 'writer', action: 'gpu_finetune_report_written' }}
  ],
  evidence_spans: [
    {{ id: 'sp1', page_no: 1, quote: 'BiLSTM đạt 98,78%', doc_id: 'vn_ctu.pdf' }}
  ]
}});

const titles = sb.steps.map(s => s.title);
console.log(JSON.stringify({{ count: sb.steps.length, titles }}));
"""
    proc = subprocess.run(["node"], input=node_code, capture_output=True, text=True, encoding="utf-8", check=True, timeout=20)
    payload = json.loads(proc.stdout.strip())
    assert payload["count"] >= 4
    joined = " | ".join(payload["titles"]).lower()
    assert "chiến lược" in joined or "p2p" in joined
    assert "p2p" in joined


def test_wave38_citation_audit_quote_enrichment_from_evidence_spans():
    """Verify citation_audit references without inline quote inherit verbatim quote via evidence_id."""
    script_path = (WEB_DIR / "assets" / "js" / "agent-motion.js").as_posix()
    node_code = f"""
const mod = require({json.dumps(script_path)});
const sb = mod.compileRunToStoryboard({{
  id: 'run_wave38_quote_enrich',
  status: 'completed',
  question: 'Độ nhạy ART là bao nhiêu?',
  reasoning_trace: [
    {{ agent: 'retrieval', action: 'cpu_max_agentic_retrieval_completed', evidence_ids: ['ev_1', 'ev_2'] }},
    {{ agent: 'fact_checker', action: 'cpu_max_fact_check_completed', evidence_ids: ['ev_1'], support_count: 1, reject_count: 0 }},
    {{
      agent: 'writer',
      action: 'citation_audit',
      citation_audit: {{
        references: [
          {{ ref_id: 1, page: 8, evidence_id: 'ev_1', document_id: 'art_doc', bbox: [273.5, 44.3, 484.7, 567.4] }},
          {{ ref_id: 2, page: 1, evidence_id: 'ev_2', document_id: 'art_doc', bbox: [56.7, 44.3, 499.3, 652.4] }}
        ]
      }}
    }}
  ],
  verified_claims: [
    {{ id: 'c_1', claim_text: 'ART sensitivity is 88.6%', evidence_ids: ['ev_1'] }}
  ],
  evidence_spans: [
    {{ id: 'ev_1', page_no: 8, doc_id: 'art_doc', quote: 'Thang điểm Aphasia Rapid Test có độ nhạy 88,6% và đặc hiệu 100%.' }},
    {{ id: 'ev_2', page_no: 1, doc_id: 'art_doc', quote: 'Chỉ số Kappa đạt 0,8130 ở mức rất tốt.' }}
  ]
}});
console.log(JSON.stringify({{
  pool: sb.evidencePool.map(e => ({{ page: e.page, quote: e.quote }})),
  fcStep: sb.steps.find(s => s.agentKey === 'fact_checker')
}}));
"""
    proc = subprocess.run(["node"], input=node_code, capture_output=True, text=True, encoding="utf-8", check=True, timeout=20)
    data = json.loads(proc.stdout.strip())
    assert len(data["pool"]) >= 2
    assert all(item["quote"] for item in data["pool"]), f"Empty quote leaked into evidencePool: {data['pool']}"
    assert "88,6%" in data["pool"][0]["quote"]
    assert data["fcStep"] and data["fcStep"]["quote"], f"Fact-Checker step missing verbatim quote: {data['fcStep']}"


def test_wave40_equation_2col_and_vietnamese_highlight_precision():
    """
    Executes the real JS Wave 40 highlight engine from `app.js` in Node.js against:
      1. Vietnamese CTU Page 4 Standard Scaler formula `(5)` with Cambria Math UTF-16 surrogate pairs
         (`𝑍𝑍 = (𝑋𝑋 − 𝜇𝜇) / 𝜎𝜎 (5)`) + full legend bullets (`● X...`, `● μ...`, `● σ là độ lệch chuẩn.`)
         — must highlight formula `(5)` + ALL 3 bullets completely, NEVER cutting off `lệch chuẩn.` or bleeding into `2.8.` / left column!
      2. Interleaved 2-column PDF stream, keeping the original Vietnamese decimal punctuation.
      3. Anti-false-positive Mode D guard: unrelated paragraph sharing only 2 common words must emit 0 ribbons.
    """
    app_js = (WEB_DIR / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    diac_src = app_js[app_js.index("  function removeDiacritics(") : app_js.index("  // ==================== 1. LOAD CHAT SESSIONS")]
    hl_src = app_js[app_js.index("  function multiplyPdfTransform(") : app_js.index("  // Bind PDF.js Toolbar Controls")]
    overlay_src = app_js[app_js.index("  function computeOverlayRectFromDescriptor(") : app_js.index("  function renderPdfRegionOverlays(")]

    node_code = f"""
const currentPdfPage = 4;
const currentPdfScale = 1.0;
const Node = {{ TEXT_NODE: 3 }};
{diac_src}
if (removeDiacritics("Trong đó: Độ nhạy đặc hiệu") !== "trong do: do nhay dac hieu") {{
  throw new Error("removeDiacritics failed Vietnamese đ/Đ normalization: " + removeDiacritics("Trong đó: Độ nhạy đặc hiệu"));
}}
function makeEl(tag) {{
  return {{
    tagName: tag.toUpperCase(),
    className: "",
    style: {{ getPropertyValue: () => "" }},
    children: [],
    appendChild(c) {{ this.children.push(c); return c; }},
    querySelectorAll() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 595, height: 842 }}; }},
  }};
}}
const document = {{ createElement: makeEl }};
{overlay_src}
{hl_src}

const pageH = 842;
const vp = {{ width: 595, height: 842, scale: 1.0, transform: [1, 0, 0, -1, 0, 842] }};
const mk = (str, x, y, w, fh = 10) => ({{ str, transform: [fh, 0, 0, fh, x, pageH - y], width: w, height: fh }});

// Case 1: Real CTU Page 4 two-column layout with Cambria Math UTF-16 surrogates for Formula (5)
const p4Items = [
  // Left column (Focal Loss)
  mk("2.6. Focal Loss", 52, 340, 85),
  mk("Focal Loss được định nghĩa bằng công thức sau:", 52, 360, 200),
  mk("FL(pt) = -α × (1 - pt)^γ × log(pt)   (4)", 52, 380, 195),
  mk("Trong đó: pt là xác suất dự đoán.", 52, 400, 175),
  mk("Công thức Isolation Forest (2)", 52, 180, 160),
  mk("c(n) = 2H(n-1) - (2(n-1)/n)   (2)", 52, 200, 180),
  mk("Điểm cách ly s(x,n) (3)", 52, 240, 160),
  mk("Trong đó: E(h(x)) là độ sâu trung bình", 52, 260, 185),
  // Right column (2.7 Standard Scaler + 2.8 Tập dữ liệu)
  mk("2.7. Standard Scaler", 295, 165, 95),
  mk("Theo de Amorim et al. (2022), Standard Scaler", 281, 185, 205),
  mk("là một kỹ thuật chuẩn hóa dữ liệu theo Z-score.", 281, 200, 205),
  mk("Công thức Standard Scaler:", 295, 270, 115),
  mk("\\uD835\\uDC4D\\uD835\\uDC4D = (\\uD835\\uDC4B\\uD835\\uDC4B − \\uD835\\uDF07\\uD835\\uDF07)", 362, 288, 70),
  mk("\\uD835\\uDF0E\\uD835\\uDF0E", 392, 301, 16),
  mk("(5)", 448, 294, 16),
  mk("Trong đó:", 295, 316, 45),
  mk("● X là giá trị gốc,", 295, 331, 86),
  mk("● μ là giá trị trung bình,", 295, 346, 108),
  mk("● σ là độ ", 295, 361, 46),
  mk("lệch chuẩn.", 341, 361, 55),
  mk("2.8. Tập dữ liệu", 295, 381, 82),
  mk("Bộ dữ liệu UNSW-NB15 được tạo ra bởi IXIA.", 281, 398, 205),
];
const hlLayer1 = makeEl("div");
const q1 = "Standard Scaler Z (5): $$Z = \\\\frac{{(X - \\\\mu)}}{{\\\\sigma}}$$ (X là giá trị gốc, \\\\mu là giá trị trung bình, \\\\sigma là độ lệch chuẩn.)";
applyYellowHighlightOnTextLayer(makeEl("div"), q1, {{ textContent: {{ items: p4Items }}, viewport: vp, highlightLayer: hlLayer1, scale: 1.0 }});
// A rewritten LaTeX string alone cannot authorize a formula or its legend.
// Use exact native PDF fragments for the positive geometry assertions.
if (hlLayer1.children.length) throw Error("Guessed formula from unverified LaTeX");
for (const part of [p4Items[12].str, p4Items[13].str, p4Items[14].str, p4Items[15].str,
                    p4Items[16].str, p4Items[17].str, p4Items[18].str + p4Items[19].str]) {{
  applyYellowHighlightOnTextLayer(makeEl("div"), part, {{ textContent: {{ items: p4Items }}, viewport: vp, highlightLayer: hlLayer1, scale: 1.0 }});
}}
const ribs1 = hlLayer1.children.map(el => ({{
  left: parseFloat(el.style.left), top: parseFloat(el.style.top),
  width: parseFloat(el.style.width), height: parseFloat(el.style.height),
}}));

// Case 2: Interleaved 2-column stream + Vietnamese comma decimal (88,6% vs 88.6%)
const p2Items = [
  mk("Left col line 1: Thong tin chung ve bai bao.", 52, 200, 180),
  mk("Right col line 1: Do nhay chung cua ART la 88,6%", 295, 200, 195),
  mk("Left col line 2: Nhan bai ngay 23/10/2024.", 52, 215, 180),
  mk("Right col line 2: va do dac hieu la 100% voi Kappa 0,8130.", 295, 215, 195),
  mk("Left col line 3: Truong Dai hoc Can Tho.", 52, 230, 180),
  mk("Right col line 3: Ket qua nay dat muc rat tot.", 295, 230, 195),
  mk("Left col line 4: Email lien he tac gia.", 52, 245, 180),
  mk("Right col line 4: Phan tich bo sung ve nhom nang.", 295, 245, 195),
  mk("Left col line 5: Tu khoa: hoc sau.", 52, 260, 180),
  mk("Right col line 5: Do nhay thap hon o nhom nhe.", 295, 260, 195),
  mk("Left col line 6: Abstract in English.", 52, 275, 180),
  mk("Right col line 6: Ket luan cua nghien cuu.", 295, 275, 195),
];
const hlLayer2 = makeEl("div");
const q2 = "Độ nhạy chung của ART là 88.6% và độ đặc hiệu là 100% với Kappa 0.8130.";
applyYellowHighlightOnTextLayer(makeEl("div"), q2, {{ textContent: {{ items: p2Items }}, viewport: vp, highlightLayer: hlLayer2, scale: 1.0 }});
if (hlLayer2.children.length) throw Error("Guessed translated passage in another column");
for (const part of ["Do nhay chung cua ART la 88,6%", "va do dac hieu la 100% voi Kappa 0,8130."]) {{
  applyYellowHighlightOnTextLayer(makeEl("div"), part, {{ textContent: {{ items: p2Items }}, viewport: vp, highlightLayer: hlLayer2, scale: 1.0 }});
}}
const ribs2 = hlLayer2.children.map(el => ({{
  left: parseFloat(el.style.left), top: parseFloat(el.style.top),
  width: parseFloat(el.style.width), height: parseFloat(el.style.height),
}}));

// Case 3: Anti-false-positive Mode D guard (unrelated numbers must NOT highlight wrong paragraph)
const hlLayer3 = makeEl("div");
const q3 = "Mô hình Transformer đạt độ chính xác 98.76% với thời gian huấn luyện 1010.49 phút.";
applyYellowHighlightOnTextLayer(makeEl("div"), q3, {{ textContent: {{ items: p2Items }}, viewport: vp, highlightLayer: hlLayer3, scale: 1.0 }});

console.log(JSON.stringify({{ ribs1, ribs2, ribs3Count: hlLayer3.children.length }}));
"""
    proc = subprocess.run(["node"], input=node_code, capture_output=True, text=True, encoding="utf-8", check=True, timeout=20)
    res = json.loads(proc.stdout.strip())

    # 1. Standard Scaler (5): must cover formula `(5)` (y~284..304) AND all 3 legend bullets up to `lệch chuẩn.` (right~398, y~355),
    #    STAY inside right column (left >= 275), and NEVER bleed into `2.8. Tập dữ liệu` (y >= 373)!
    r1 = res["ribs1"]
    assert len(r1) >= 5, f"Expected formula + legend ribbons, got: {r1}"
    assert all(r["left"] >= 275 for r in r1), f"Bled into left column: {r1}"
    assert any(275 <= r["top"] <= 298 for r in r1), f"Missed actual formula Z=(X-μ)/σ (5): {r1}"
    assert any(320 <= r["top"] <= 335 for r in r1), f"Missed bullet 'X là giá trị gốc': {r1}"
    last_bullet = [r for r in r1 if 348 <= r["top"] <= 366]
    assert last_bullet and (last_bullet[0]["left"] + last_bullet[0]["width"]) >= 390, (
        f"Truncated 'lệch chuẩn.' on last bullet: {last_bullet}"
    )
    assert all(r["top"] < 370 for r in r1), f"Bled into '2.8. Tập dữ liệu': {r1}"

    # 2. Interleaved 2-column Vietnamese comma/dot decimals: must stay strictly in right column (`left >= 285`)
    r2 = res["ribs2"]
    assert len(r2) == 2, f"Expected 2 exact lines in right column, got: {r2}"
    assert all(r["left"] >= 285 for r in r2), f"Crossed 2-column gutter: {r2}"

    # 3. Unrelated numeric quote must produce ZERO false-positive ribbons
    assert res["ribs3Count"] == 0, f"False positive highlight emitted: {res['ribs3Count']}"


def test_wave41_generalized_tables_latex_decimals_and_zero_false_positives():
    """Wave 41: Single-column tables must NEVER split at x=0.5W, LaTeX spaced decimals must join,
    flattened single-line Markdown pipe tables must match ALL rows, A1-clauses must never drop a sentence,
    and unrelated quotes sharing a year + generic word must produce ZERO false-positive highlights."""
    app_js = (WEB_DIR / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    m_rem = re.search(r"function removeDiacritics[\s\S]*?\n  \}", app_js)
    assert m_rem
    m_hl_start = app_js.index("  function multiplyPdfTransform")
    m_hl_end = app_js.index("  // Bind PDF.js Toolbar Controls")
    hl_block = m_rem.group(0) + "\n" + app_js[m_hl_start:m_hl_end]

    node_code = f"""
const currentPdfScale = 1.0;
let currentPdfPage = 1;
const Node = {{ TEXT_NODE: 3 }};
function makeEl(tag) {{
  return {{
    tag, className: "",
    style: {{ _p: {{}}, setProperty(k,v){{ this._p[k]=v; }}, getPropertyValue(k){{ return this._p[k]||""; }} }},
    children: [],
    appendChild(c){{ this.children.push(c); return c; }},
    querySelectorAll(){{ return []; }},
    getBoundingClientRect(){{ return {{ left:0, top:0, width:0, height:0 }}; }},
  }};
}}
const document = {{ createElement: makeEl }};
{hl_block}

const vp = {{ width: 612, height: 792, scale: 1.0, transform: [1, 0, 0, -1, 0, 792] }};
const mk = (str, x, y, w, h = 10) => ({{ str, width: w, height: h, transform: [h, 0, 0, h, x, 792 - y] }});

// Case 1: Single-column paper with word-by-word prose AND a 5-column table (like LoRA Table 4)
const singleColTableItems = [
  // Full-width single-column prose split word-by-word across center x=306
  mk("Table 4:", 72, 90, 42), mk("Performance", 118, 90, 62), mk("of", 184, 90, 12),
  mk("different", 200, 90, 44), mk("adaptation", 248, 90, 54), mk("methods", 306, 90, 46),
  mk("evaluated", 356, 90, 50), mk("on", 410, 90, 14), mk("GPT-3", 428, 90, 34), mk("175B.", 466, 90, 30),
  mk("We", 72, 105, 16), mk("compare", 92, 105, 44), mk("trainable", 140, 105, 44),
  mk("parameter", 188, 105, 52), mk("counts", 244, 105, 36), mk("and", 284, 105, 20),
  mk("downstream", 308, 105, 64), mk("task", 376, 105, 24), mk("accuracy", 404, 105, 46), mk("below.", 454, 105, 34),
  // 5-column table rows
  mk("GPT-3 (FT)", 110, 140, 65), mk("175,255.8M", 215, 140, 62), mk("73.8", 315, 140, 24), mk("89.5", 370, 140, 24), mk("52.0/28.0/44.5", 425, 140, 78),
  mk("GPT-3 (LoRA)", 110, 156, 72), mk("4.7M", 225, 156, 30), mk("73.4", 315, 156, 24), mk("91.7", 370, 156, 24), mk("53.8/29.8/45.9", 425, 156, 78),
  mk("GPT-3 (LoRA)", 110, 172, 72), mk("37.7M", 225, 172, 34), mk("74.0", 315, 172, 24), mk("91.6", 370, 172, 24), mk("53.4/29.2/45.1", 425, 172, 78),
];
const hl1 = makeEl("div");
applyYellowHighlightOnTextLayer(
  makeEl("div"),
  "GPT-3 (LoRA) 4.7M 73.4 91.7 53.8/29.8/45.9 GPT-3 (LoRA) 37.7M 74.0 91.6 53.4/29.2/45.1",
  {{ textContent: {{ items: singleColTableItems }}, viewport: vp, highlightLayer: hl1, scale: 1.0 }}
);
const ribs1 = hl1.children.map(el => ({{ left: parseFloat(el.style.left), top: parseFloat(el.style.top), right: parseFloat(el.style.left) + parseFloat(el.style.width) }}));

// Case 2: LaTeX spaced decimals (`0 . 001`, `− 4 . 14`, `− 8 . 55`) + multi-sentence quote (A1-clauses must NOT drop sentence 2!)
const latexProseItems = [
  mk("At three years, the low-state slope is", 72, 220, 195),
  mk("+", 270, 220, 7), mk("3", 279, 220, 6), mk(".", 286, 220, 3), mk("71", 290, 220, 12),
  mk("basis points.", 306, 220, 72),
  mk("The interaction is", 72, 236, 95),
  mk("−", 170, 236, 7), mk("4", 180, 236, 6), mk(".", 187, 236, 3), mk("14", 191, 236, 12),
  mk("with interval [", 207, 236, 72),
  mk("−", 281, 236, 7), mk("8", 291, 236, 6), mk(".", 298, 236, 3), mk("55", 302, 236, 12),
  mk(", 0", 315, 236, 14), mk(".", 330, 236, 3), mk("28", 334, 236, 12), mk("].", 347, 236, 10),
  mk("Unrelated footer note for 2024 model study.", 72, 310, 220),
];
const hl2 = makeEl("div");
applyYellowHighlightOnTextLayer(
  makeEl("div"),
  "At three years, the low-state slope is +3.71 basis points. The interaction is −4.14 with interval [−8.55, 0.28].",
  {{ textContent: {{ items: latexProseItems }}, viewport: vp, highlightLayer: hl2, scale: 1.0 }}
);
const ribs2 = hl2.children.map(el => ({{ left: parseFloat(el.style.left), top: parseFloat(el.style.top), right: parseFloat(el.style.left) + parseFloat(el.style.width) }}));

// Case 3: Flattened single-line Markdown pipe table with empty first cells (`| | High minus low | ... |`)
const pipeTableItems = [
  mk("3 years", 72, 400, 40), mk("Low spread", 140, 400, 58), mk("3", 230, 400, 6), mk(".", 237, 400, 3), mk("71", 241, 400, 12), mk("0.1098", 320, 400, 36), mk("68", 390, 400, 14),
  mk("High minus low", 140, 416, 78), mk("−", 224, 416, 7), mk("4", 233, 416, 6), mk(".", 240, 416, 3), mk("14", 244, 416, 12), mk("0.1018", 320, 416, 36), mk("68", 390, 416, 14),
  mk("High spread", 140, 432, 62), mk("−", 224, 432, 7), mk("0", 233, 432, 6), mk(".", 240, 432, 3), mk("42", 244, 432, 12), mk("0.6722", 320, 432, 36), mk("68", 390, 432, 14),
];
const hl3 = makeEl("div");
const flatPipe = "| Maturity | Contrast | Effect | Wild p | N | | --- | --- | --- | --- | --- | | 3 years | Low spread | 3.71 | 0.1098 | 68 | | | High minus low | −4.14 | 0.1018 | 68 | | | High spread | −0.42 | 0.6722 | 68 |";
applyYellowHighlightOnTextLayer(makeEl("div"), flatPipe, {{ textContent: {{ items: pipeTableItems }}, viewport: vp, highlightLayer: hl3, scale: 1.0 }});
const ribs3 = hl3.children.map(el => ({{ top: parseFloat(el.style.top), left: parseFloat(el.style.left), right: parseFloat(el.style.left) + parseFloat(el.style.width) }}));

// Case 4: Anti-false-positive on unseen page sharing 1 year (`2024`) + 1 generic word (`model`)
const hl4 = makeEl("div");
applyYellowHighlightOnTextLayer(
  makeEl("div"),
  "The quantum transformer model published in 2024 achieves 99.4% accuracy on synthetic climate benchmarks.",
  {{ textContent: {{ items: latexProseItems }}, viewport: vp, highlightLayer: hl4, scale: 1.0 }}
);

console.log(JSON.stringify({{ ribs1, ribs2, ribs3, ribs4Count: hl4.children.length }}));
"""
    proc = subprocess.run(["node"], input=node_code, capture_output=True, text=True, encoding="utf-8", check=True, timeout=20)
    res = json.loads(proc.stdout.strip())

    # 1. Both LoRA rows MUST cover BOTH left (`GPT-3 (LoRA)` ~x=110) AND right (`53.8/29.8/45.9` ~x=503)
    r1 = res["ribs1"]
    assert any(r["left"] <= 115 for r in r1), f"Missed left column of single-col table: {r1}"
    assert any(r["right"] >= 495 for r in r1), f"Missed right column of single-col table: {r1}"

    # 2. Both sentences including LaTeX spaced decimals (`3.71`, `−4.14`, `−8.55, 0.28`) MUST be highlighted
    r2 = res["ribs2"]
    assert len(r2) == 2, f"Expected both prose sentences highlighted, got: {r2}"
    assert r2[1]["right"] >= 346, f"Sentence 2 truncated before [−8.55, 0.28]: {r2}"

    # 3. ALL 3 rows of flattened single-line Markdown pipe table MUST be highlighted
    r3 = res["ribs3"]
    y_bands = {round(r["top"] / 10) for r in r3}
    assert len(y_bands) == 3, f"Expected all 3 pipe table rows highlighted, got: {r3}"

    # 4. Unrelated quote sharing only `2024` + `model` MUST emit ZERO highlights
    assert res["ribs4Count"] == 0, f"False positive highlight emitted: {res['ribs4Count']}"


def test_wave41_lifecycle_timers_pause_and_backend_sanitizer():
    """Wave 41: Verify monotonic paintToken/sweepTimer cancellation, session-switch stage destruction,
    Tab 3 full-phase Pause/Resume & non-freeze visibility, overlapping cluster dedup, and backend running-header sanitizer."""
    app_js = (WEB_DIR / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    motion_js = (WEB_DIR / "assets" / "js" / "agent-motion.js").read_text(encoding="utf-8")

    # Frontend lifecycle & sync guards
    assert "function destroyInlineMotionStages()" in app_js
    assert "function pauseAllInlineMotionReplays()" in app_js
    assert "onReplayEnd:" in app_js
    assert "window._rdLiveSwitchingUrl" in app_js

    # PdfAgentOverlay race guards + full table cap + replay completion
    assert "paintToken: 0" in motion_js
    assert "sweepTimer: null" in motion_js
    assert "cancelSweepTimer();" in motion_js
    assert "myToken !== state.paintToken" in motion_js
    assert "const maxRibs = 28;" in motion_js
    assert "function onReplayComplete(" in motion_js

    # Tab 3 full-phase Pause/Resume + non-freeze + cluster overlap dedup
    assert "pendingPhaseTasks: []" in motion_js
    assert "function schedulePhaseTask(" in motion_js
    assert "function pauseTheatre()" in motion_js
    assert "function resumeTheatre()" in motion_js
    assert "if (hadPendingPhases)" in motion_js
    assert "const overlapRatio = inter / Math.min(newArea, oldArea);" in motion_js

    # Backend running-header sanitizer & oversized bbox filter
    from api.research_runs import _sanitize_live_quote, _extract_live_pdf_targets

    vn_cleaned = _sanitize_live_quote("TẠP CHÍ NGHIÊN CỨU Y HỌC\nThang điểm ART có độ nhạy 88,6% và độ đặc hiệu 100%.")
    assert vn_cleaned.startswith("Thang điểm ART"), f"Failed to strip Vietnamese running header: {vn_cleaned}"

    intl_cleaned = _sanitize_live_quote("Published as a conference paper at ICLR 2022\nLoRA reduces trainable parameters by 10,000x.")
    assert intl_cleaned.startswith("LoRA reduces"), f"Failed to strip ICLR running header: {intl_cleaned}"

    targets = _extract_live_pdf_targets(
        state={},
        output={
            "evidence_spans": [
                {
                    "page_no": 4,
                    "doc_id": "d1",
                    "quote": "arXiv:2106.09685v2 [cs.CL] 16 Oct 2021\nLoRA freezes pretrained weights and injects rank decomposition matrices.",
                    "bbox": [0.05, 0.05, 0.95, 0.92],  # Giant 87%-height chunk bbox -> MUST be stripped!
                }
            ]
        },
        sources=[{"id": "d1", "name": "lora.pdf", "path": "lora.pdf"}],
        role="writer",
    )
    assert len(targets) == 1
    assert targets[0]["quote"].startswith("LoRA freezes")
    assert targets[0]["bbox"] is None, f"Giant chunk bbox was NOT rejected: {targets[0]['bbox']}"

    # Writer steps MUST inherit enriched verbatim quote from evidencePool (never null quote wiping highlights!)
    node_writer_check = r"""
const M = require("./src/web/assets/js/agent-motion.js");
const sb = M.compileRunToStoryboard({
  id: "run_writer_quote_test",
  status: "completed",
  question: "Compare LoRA Table 4",
  evidence_spans: [
    { id: "ev_1", doc_id: "lora", catalog_id: "doc_lora", page_no: 8, quote: "GPT-3 (LoRA) 4.7M 73.4 91.7 53.8/29.8/45.9" }
  ],
  reasoning_trace: [
    { action: "writer_node", agent: "writer", details: "Wrote answer" },
    { action: "citation_audit", agent: "writer", references: [{ evidence_id: "ev_1", page: 8, catalog_id: "doc_lora" }] },
    { action: "supervisor_hub_dispatched", agent: "supervisor", next_node: "__end__", next_role: "__end__" }
  ]
}, {});
const writerSteps = sb.steps.filter(s => s.agentKey === "writer");
const finalStep = sb.steps[sb.steps.length - 1];
console.log(JSON.stringify({
  writerQuotes: writerSteps.map(s => s.quote),
  finalRole: finalStep.agentKey,
  finalPage: finalStep.pdfPage,
}));
"""
    proc = subprocess.run(["node", "-e", node_writer_check], capture_output=True, text=True, encoding="utf-8", check=True)
    wres = json.loads(proc.stdout.strip())
    assert wres["writerQuotes"] and all(q and "4.7M" in q for q in wres["writerQuotes"]), f"Writer lost quote: {wres}"
    assert wres["finalRole"] == "writer" and wres["finalPage"] == 8, f"Storyboard should terminate cleanly at Writer: {wres}"

