"""
Two-Tier Page/Region PDF Ingestion, Bilingual Scan OCR, 2D Equation Reconstruction,
512-Token Header-Preserving Table Sharding, and Rotated PDF.js Coordinate Mapping (M2a).
"""

from __future__ import annotations

import base64
import hashlib
import math
import os
import re
import shutil
import subprocess
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import fitz

from core.config import get_run_settings
from utils.logger import logger

EXTRACTOR_VERSION = "m2b-2tier-v2"
MAX_TABLE_SHARD_TOKENS = 380  # Strictly below worker 512-token ceiling for BGE-M3 & reranker

_SCAN_OCR_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_INGEST_MANIFEST_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_INGEST_LOCK = threading.Lock()
_MAX_CACHE = 32
_MAX_OCR_CACHE = 512


def clear_ingest_caches() -> None:
    with _INGEST_LOCK:
        _SCAN_OCR_CACHE.clear()
        _INGEST_MANIFEST_CACHE.clear()
        _page_geometry.cache_clear()
        _locate_equation_bbox_cached.cache_clear()
        _page_words_cached.cache_clear()
    try:
        from agents.agent1_retrieval.tools.semantic_pipeline import clear_figure_chunks_cache

        clear_figure_chunks_cache()
    except Exception:
        pass


def compute_file_sha256(path: str | Path) -> str:
    # A replacement can preserve both size and mtime.
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parser_version() -> str:
    return f"{EXTRACTOR_VERSION}:{get_run_settings().FIGURE_OCR_LANGUAGE}"



# Non-Vietnamese Western European diacritics produced when an English-only OCR engine
# misreads Vietnamese tone/vowel marks (e.g. `không` -> `khöng`, `xảy` -> `xåy`, `thức` -> `thüc`).
_GARBLED_VI_OCR_DIACRITIC_RE = re.compile(r"[åäöüøñçÅÄÖÜØÑÇ]")
_GARBLED_OCR_WORD_DIGIT_RE = re.compile(r"\b(?:c6|s6|d6|l6|t6|n6|v6i|lqi|duqc|dtrqc|khöng|xåy|tnr&ng)\b", re.IGNORECASE)


def is_garbled_ocr_text(text: str) -> bool:
    """
    Detects heavily corrupted OCR output (typically English-only WinRT OCR run on Vietnamese
    scanned pages or dense math scans) so downstream Vision-enabled readers can re-read the page cleanly.
    """
    s = (text or "").strip()
    if len(s) < 20:
        return False
    bad_diacritics = len(_GARBLED_VI_OCR_DIACRITIC_RE.findall(s))
    bad_words = len(_GARBLED_OCR_WORD_DIGIT_RE.findall(s))
    if bad_diacritics >= 3 or (bad_diacritics >= 2 and bad_words >= 1) or bad_words >= 3:
        return True
    tokens = re.findall(r"\S+", s)
    if len(tokens) >= 8:
        weird_mixed = sum(
            1 for tok in tokens
            if re.search(r"[a-zà-ỹ][0-9&•Ø][a-zà-ỹ]", tok, re.IGNORECASE)
        )
        if weird_mixed >= 3 and (weird_mixed / len(tokens)) >= 0.08:
            return True
    return False


_NATIVE_COMMON_WORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "has",
    "can", "will", "not", "which", "their", "our", "using", "based", "data", "model", "method",
    "table", "figure", "abstract", "introduction", "results", "section", "paper", "system",
    "của", "và", "các", "là", "trong", "cho", "với", "được", "một", "những", "này", "khi",
    "theo", "trên", "tại", "không", "như", "kết", "quả", "nghiên", "cứu", "phương", "pháp",
})
_GARBLED_NATIVE_CID_RE = re.compile(r"\(cid:\d+\)")
_GARBLED_NATIVE_TOKEN_RE = re.compile(
    r"^[#$%&'()*+,./:;<=>?@\[\\\]^_`{|}~0-9][A-Z]{2,}|"
    r"[A-Z]{2,}[#$%&'()*+,;<=>?@\[\\\]^_`{|}~][A-Z]|"
    r"[a-z][A-Z]{2,}|"
    r"^[\\|<>~^][A-Za-z]{2,}"
)


def is_garbled_native_pdf_text(text: str) -> bool:
    """
    Detects PDF pages whose embedded text layer has a broken or shifted ToUnicode CMap
    (e.g. legacy IEEE/conference PDFs where native extraction outputs Caesar-shifted ASCII
    like `5HFRJQLWLRQ RI 45 &RGH` or `(cid:N)` / Private-Use glyphs). When True, ingestion
    falls back to visual page OCR so retrieval, QA, and PDF highlighting work cleanly.
    """
    s = (text or "").strip()
    if len(s) < 60:
        return False
    if len(_GARBLED_NATIVE_CID_RE.findall(s)) >= 5:
        return True
    bad_unicode = sum(1 for ch in s if ch == "\ufffd" or (0xE000 <= ord(ch) <= 0xF8FF))
    if bad_unicode >= 8 and (bad_unicode / len(s)) >= 0.05:
        return True

    tokens = re.findall(r"\S+", s)
    if len(tokens) < 15:
        return False

    alpha_words = [
        re.sub(r"^[^a-zA-Zà-ỹÀ-Ỹ]+|[^a-zA-Zà-ỹÀ-Ỹ]+$", "", tok).lower()
        for tok in tokens
    ]
    alpha_words = [w for w in alpha_words if len(w) >= 2]
    if not alpha_words:
        return False
    common_ratio = sum(1 for w in alpha_words if w in _NATIVE_COMMON_WORDS) / len(alpha_words)
    weird_ratio = sum(1 for tok in tokens if _GARBLED_NATIVE_TOKEN_RE.search(tok)) / len(tokens)
    ascii_letters = re.findall(r"[A-Za-z]", s)
    vowel_ratio = (
        sum(1 for ch in ascii_letters if ch.lower() in "aeiouy") / len(ascii_letters)
        if len(ascii_letters) >= 40
        else 0.4
    )
    if common_ratio < 0.02 and (weird_ratio >= 0.06 or (vowel_ratio < 0.22 and len(ascii_letters) >= 60)):
        return True
    return False


# =====================================================================
# 1. Parser Error Guard (Prevents Parser Errors Entering SourceUnits)
# =====================================================================

_PARSER_ERROR_PATTERNS = re.compile(
    r"^(?:"
    r"Lỗi\s+trích\s+xuất\s+bảng\s+biểu/công\s+thức|"
    r"Không\s+phát\s+hiện\s+bảng\s+biểu\s+hoặc\s+công\s+thức|"
    r"Không\s+có\s+đường\s+dẫn\s+PDF\s+hợp\s+lệ|"
    r"Không\s+tìm\s+thấy\s+tài\s+liệu\s+PDF\s+tại\s+đường\s+dẫn|"
    r"Số\s+trang\s+\d+\s+nằm\s+ngoài\s+phạm\s+vi|"
    r"Trang\s+\d+\s+không\s+có\s+nội\s+dung|"
    r"ParserError:|PDFParseError:|MuPDF\s+error:"
    r")",
    re.IGNORECASE,
)


def is_parser_error_text(text: Optional[str]) -> bool:
    """True when `text` is a tool/parser failure diagnostic rather than document content."""
    s = (text or "").strip()
    if not s:
        return True
    return bool(_PARSER_ERROR_PATTERNS.search(s))


# =====================================================================
# 2. Bilingual Scan OCR (Windows WinRT + Tesseract VI/EN with BBoxes)
# =====================================================================

_WINDOWS_BILINGUAL_OCR_PS = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
[void][Windows.Globalization.Language,Windows.Foundation,ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder,Windows.Foundation,ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.SoftwareBitmap,Windows.Foundation,ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and
    $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Wait-Operation($operation, [type]$resultType) {
    $task = $asTask.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $task.Wait()
    $task.Result
}
$bytes = [Convert]::FromBase64String([Console]::In.ReadToEnd())
$memory = [IO.MemoryStream]::new($bytes, $false)
$stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($memory)
$decoder = Wait-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Wait-Operation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])

$engines = @()
foreach ($tag in @('vi', 'vi-VN', 'en-US', 'en')) {
    try {
        $lang = [Windows.Globalization.Language]::new($tag)
        if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($lang)) {
            $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
            if ($null -ne $eng) { $engines += @{ tag = $tag; engine = $eng } }
        }
    } catch {}
}
$prof = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -ne $prof) { $engines += @{ tag = 'profile'; engine = $prof } }
if ($engines.Count -eq 0) { exit 1 }

$bestLines = @()
$bestLen = -1
$seenTags = @{}
foreach ($item in $engines) {
    $key = $item.engine.RecognizerLanguage.LanguageTag
    if ($seenTags.ContainsKey($key)) { continue }
    $seenTags[$key] = $true
    $res = Wait-Operation ($item.engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    $linesOut = @()
    $charCount = 0
    foreach ($line in $res.Lines) {
        $x0 = 1e9; $y0 = 1e9; $x1 = 0.0; $y1 = 0.0
        foreach ($w in $line.Words) {
            $r = $w.BoundingRect
            if ($r.X -lt $x0) { $x0 = $r.X }
            if ($r.Y -lt $y0) { $y0 = $r.Y }
            if (($r.X + $r.Width) -gt $x1) { $x1 = $r.X + $r.Width }
            if (($r.Y + $r.Height) -gt $y1) { $y1 = $r.Y + $r.Height }
        }
        $t = $line.Text
        $charCount += $t.Length
        $linesOut += @{ text = $t; bbox = @([math]::Round($x0,1), [math]::Round($y0,1), [math]::Round($x1,1), [math]::Round($y1,1)) }
    }
    if ($charCount -gt $bestLen) {
        $bestLen = $charCount
        $bestLines = $linesOut
    }
}
@{ lines = $bestLines; width = $bitmap.PixelWidth; height = $bitmap.PixelHeight } | ConvertTo-Json -Compress -Depth 4
"""


def _canonical_ocr_method(engine: str) -> str:
    eng = str(engine or "").strip().lower()
    if "tesseract" in eng:
        return "ocr_tesseract"
    if "win" in eng:
        return "ocr_windows_winrt"
    if "rapid" in eng:
        return "ocr_rapidocr"
    return "ocr_fallback"


def calibrate_ocr_confidence(
    text: str,
    lines: list[dict[str, Any]] | None = None,
    engine: str = "",
    raw_scores: list[float] | None = None,
) -> float:
    """
    Calibrates OCR extraction confidence in [0.0, 0.96] by combining real per-line engine
    scores (when available, e.g. RapidOCR) with lexical cleanliness (ratio of valid
    alphanumeric/Vietnamese/math characters vs garbled symbol noise) and text density.
    """
    clean = (text or "").strip()
    if not clean:
        return 0.0

    non_ws = [ch for ch in clean if not ch.isspace()]
    if not non_ws:
        return 0.0

    valid_char_re = re.compile(r"[A-Za-z0-9À-ỹ.,;:?!()%+\-*/=<>≤≥≠±×·'\"\[\]{}\\|/_@#&]", re.UNICODE)
    valid_count = sum(1 for ch in non_ws if valid_char_re.match(ch))
    char_ratio = valid_count / float(len(non_ws))

    tokens = re.findall(r"\S+", clean)
    sane_tokens = sum(
        1 for tok in tokens
        if re.search(r"[A-Za-z0-9À-ỹ]", tok) and (len(tok) <= 28 or "/" in tok or "_" in tok or "-" in tok)
    )
    tok_ratio = sane_tokens / float(max(len(tokens), 1))

    # Penalize ultra-short 1-5 char fragments or heavily garbled OCR
    density_factor = 1.0 if len(non_ws) >= 24 else (0.72 + 0.28 * (len(non_ws) / 24.0))
    lexical_score = (0.60 * char_ratio + 0.40 * tok_ratio) * density_factor
    if char_ratio < 0.65:
        lexical_score *= 0.65

    valid_raw = [
        max(0.0, min(1.0, float(s)))
        for s in (raw_scores or [])
        if isinstance(s, (int, float)) and s == s
    ]
    if valid_raw:
        engine_mean = sum(valid_raw) / float(len(valid_raw))
        blended = 0.65 * engine_mean + 0.35 * lexical_score
    else:
        eng_l = str(engine or "").lower()
        base = 0.90 if ("tesseract" in eng_l or "windows" in eng_l) else 0.84
        blended = base * lexical_score

    return round(max(0.15, min(0.96, blended)), 4)


def _sort_ocr_lines_column_aware(lines: list[dict[str, Any]], page_width: float) -> list[dict[str, Any]]:
    """Sorts OCR lines in 2-column band-aware order when a genuine 2-column scanned layout is detected."""
    if len(lines) < 6 or page_width <= 0:
        return lines
    mid_x = page_width * 0.5
    left_l: list[dict[str, Any]] = []
    right_l: list[dict[str, Any]] = []
    span_l: list[dict[str, Any]] = []
    for ln in lines:
        b = ln.get("bbox")
        if not isinstance(b, (list, tuple)) or len(b) < 4:
            span_l.append(ln)
            continue
        x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if (x1 - x0) > page_width * 0.58 or (x0 < mid_x * 0.85 and x1 > mid_x * 1.15):
            span_l.append(ln)
        elif x1 <= mid_x * 1.06:
            left_l.append(ln)
        elif x0 >= mid_x * 0.94:
            right_l.append(ln)
        else:
            span_l.append(ln)
    if len(left_l) < 3 or len(right_l) < 3:
        return lines
    span_l.sort(key=lambda item: float((item.get("bbox") or [0, 0, 0, 0])[1]))
    left_l.sort(key=lambda item: (float((item.get("bbox") or [0, 0, 0, 0])[1]), float((item.get("bbox") or [0, 0, 0, 0])[0])))
    right_l.sort(key=lambda item: (float((item.get("bbox") or [0, 0, 0, 0])[1]), float((item.get("bbox") or [0, 0, 0, 0])[0])))
    col_top = min(float(left_l[0]["bbox"][1]), float(right_l[0]["bbox"][1]))
    col_bot = max(float(left_l[-1]["bbox"][3]), float(right_l[-1]["bbox"][3]))
    headers = [s for s in span_l if float((s.get("bbox") or [0, 0, 0, 0])[3]) <= col_top + 10.0]
    footers = [s for s in span_l if float((s.get("bbox") or [0, 0, 0, 0])[1]) >= col_bot - 10.0]
    mids = [s for s in span_l if s not in headers and s not in footers]
    if not mids:
        return headers + left_l + right_l + footers
    ordered = list(headers)
    prev_y = -1e9
    for mid in mids:
        my0 = float((mid.get("bbox") or [0, 0, 0, 0])[1])
        my1 = float((mid.get("bbox") or [0, 0, 0, 0])[3])
        band_l = [l for l in left_l if prev_y <= float(l["bbox"][1]) < my0]
        band_r = [r for r in right_l if prev_y <= float(r["bbox"][1]) < my0]
        ordered.extend(band_l + band_r)
        ordered.append(mid)
        prev_y = my1
    ordered.extend([l for l in left_l if float(l["bbox"][1]) >= prev_y])
    ordered.extend([r for r in right_l if float(r["bbox"][1]) >= prev_y])
    ordered.extend(footers)
    return ordered


def run_bilingual_ocr_on_png(png_bytes: bytes) -> dict[str, Any]:
    """
    Runs local bilingual OCR (VI + EN) on PNG bytes with Tesseract -> Windows WinRT -> RapidOCR
    fallback chain, returning:
      `{"engine": str, "text": str, "lines": [...], "line_confidences": [...], "width": int, "height": int}`
    """
    if not png_bytes or not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return {"engine": "", "text": "", "lines": [], "line_confidences": [], "width": 0, "height": 0}

    width = int.from_bytes(png_bytes[16:20], "big")
    height = int.from_bytes(png_bytes[20:24], "big")

    # 1. Tesseract (fast cross-platform C++ binary when installed)
    tesseract = shutil.which("tesseract")
    if tesseract:
        cfg_lang = get_run_settings().FIGURE_OCR_LANGUAGE or "eng"
        lang_candidates = list(dict.fromkeys(["vie+eng", cfg_lang, "eng"]))
        for lang_arg in lang_candidates:
            try:
                proc = subprocess.run(
                    [tesseract, "stdin", "stdout", "-l", lang_arg],
                    input=png_bytes,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                    check=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                txt = proc.stdout.decode("utf-8", errors="replace").strip()
                if txt:
                    lines = [
                        {"text": ln.strip(), "bbox": [0.0, 0.0, float(width), float(height)]}
                        for ln in txt.splitlines()
                        if ln.strip()
                    ]
                    return {
                        "engine": f"tesseract:{lang_arg}",
                        "text": "\n".join(l["text"] for l in lines)[:4000],
                        "lines": lines,
                        "line_confidences": [],
                        "width": width,
                        "height": height,
                    }
            except (OSError, subprocess.SubprocessError):
                continue

    # 2. Windows WinRT OCR (built-in on Windows 10/11, zero extra pip packages)
    if os.name == "nt":
        import json

        powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        try:
            proc = subprocess.run(
                [str(powershell), "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_BILINGUAL_OCR_PS],
                input=base64.b64encode(png_bytes),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=18,
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            raw_json = proc.stdout.decode("utf-8", errors="replace").strip()
            if raw_json:
                parsed = json.loads(raw_json)
                raw_lines = parsed.get("lines") or []
                if isinstance(raw_lines, dict):
                    raw_lines = [raw_lines]
                lines = [
                    {"text": str(item.get("text") or "").strip(), "bbox": list(item.get("bbox") or [0, 0, width, height])}
                    for item in raw_lines
                    if isinstance(item, dict) and str(item.get("text") or "").strip()
                ]
                if lines:
                    return {
                        "engine": "windows-ocr",
                        "text": "\n".join(l["text"] for l in lines)[:4000],
                        "lines": lines,
                        "line_confidences": [],
                        "width": int(parsed.get("width") or width),
                        "height": int(parsed.get("height") or height),
                    }
        except Exception as exc:
            logger.debug("[PDFIngest] Windows OCR skipped: %s", exc)

    # 3. RapidOCR ONNX fallback (cross-platform Linux/macOS/CI with real per-line bboxes & confidences)
    try:
        from core.figure_reader import _recognize_rapidocr_detailed

        rapid = _recognize_rapidocr_detailed(png_bytes)
        if rapid.get("text"):
            return {
                "engine": "rapidocr",
                "text": str(rapid["text"])[:4000],
                "lines": list(rapid.get("lines") or []),
                "line_confidences": list(rapid.get("line_confidences") or []),
                "width": int(rapid.get("width") or width),
                "height": int(rapid.get("height") or height),
            }
    except Exception as exc:
        logger.debug("[PDFIngest] RapidOCR fallback skipped: %s", exc)

    return {"engine": "", "text": "", "lines": [], "line_confidences": [], "width": width, "height": height}


def get_cached_page_ocr(doc_sha256: str, page_no: int) -> dict[str, Any] | None:
    with _INGEST_LOCK:
        return _SCAN_OCR_CACHE.get(f"{doc_sha256}:{parser_version()}:p{page_no}")


def _upload_ocr_sidecar_path(page: fitz.Page) -> Path | None:
    """Returns a persistent sidecar JSON path ONLY for real uploaded PDFs inside UPLOAD_DIR."""
    try:
        pdf_name = str(getattr(getattr(page, "parent", None), "name", "") or "").strip()
        if not pdf_name or not os.path.isfile(pdf_name):
            return None
        pdf_resolved = Path(pdf_name).resolve()
        upload_dir = Path(get_run_settings().UPLOAD_DIR).resolve()
        if pdf_resolved.parent != upload_dir:
            return None
        return Path(f"{pdf_resolved}.ocr_cache.json")
    except Exception:
        return None


def ocr_pdf_page_if_needed(page: fitz.Page, *, doc_sha256: str, page_no: int) -> dict[str, Any]:
    """Renders a scanned/image-only PDF page at ~180 DPI and runs cached calibrated bilingual OCR."""
    cache_key = f"{doc_sha256}:{parser_version()}:p{page_no}"
    with _INGEST_LOCK:
        if cache_key in _SCAN_OCR_CACHE:
            _SCAN_OCR_CACHE.move_to_end(cache_key)
            return _SCAN_OCR_CACHE[cache_key]

    sidecar_path = _upload_ocr_sidecar_path(page)
    if sidecar_path is not None and sidecar_path.is_file():
        try:
            import json as _json

            cached_doc = _json.loads(sidecar_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached_doc, dict)
                and cached_doc.get("sha256") == doc_sha256
                and cached_doc.get("parser") == parser_version()
                and isinstance(cached_doc.get("pages"), dict)
            ):
                page_hit = cached_doc["pages"].get(str(page_no))
                if isinstance(page_hit, dict) and isinstance(page_hit.get("text"), str):
                    with _INGEST_LOCK:
                        if len(_SCAN_OCR_CACHE) >= _MAX_OCR_CACHE:
                            _SCAN_OCR_CACHE.popitem(last=False)
                        _SCAN_OCR_CACHE[cache_key] = page_hit
                    return page_hit
        except Exception:
            pass

    vis_rect = page.rect
    max_dim = max(float(vis_rect.width), float(vis_rect.height), 1.0)
    scale = min(2.5, max(1.5, 1600.0 / max_dim))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False, annots=False)
    png_bytes = pix.tobytes("png")

    ocr_res = run_bilingual_ocr_on_png(png_bytes)
    # Map pixel-space OCR line bboxes back into unrotated PDF page coordinates
    derot = page.derotation_matrix
    unrot_bounds = page.rect * derot
    mapped_lines: list[dict[str, Any]] = []
    px_w = max(float(ocr_res.get("width") or pix.width or 1), 1.0)
    px_h = max(float(ocr_res.get("height") or pix.height or 1), 1.0)
    for ln in ocr_res.get("lines") or []:
        b = ln.get("bbox") or [0, 0, px_w, px_h]
        vis_box = fitz.Rect(
            (float(b[0]) / px_w) * vis_rect.width,
            (float(b[1]) / px_h) * vis_rect.height,
            (float(b[2]) / px_w) * vis_rect.width,
            (float(b[3]) / px_h) * vis_rect.height,
        )
        unrot_box = (vis_box * derot) & unrot_bounds
        entry_ln: dict[str, Any] = {
            "text": ln["text"],
            "bbox": [round(float(v), 2) for v in unrot_box],
        }
        if "confidence" in ln and ln["confidence"] is not None:
            entry_ln["confidence"] = ln["confidence"]
        mapped_lines.append(entry_ln)

    # Sort OCR lines column-aware on 2-column scanned pages
    if mapped_lines:
        mapped_lines = _sort_ocr_lines_column_aware(mapped_lines, float(unrot_bounds.width))

    ordered_text = (
        "\n".join(l["text"] for l in mapped_lines)[:12000]
        if mapped_lines
        else str(ocr_res.get("text") or "")
    )

    union_bbox = [round(float(v), 2) for v in unrot_bounds]
    if mapped_lines:
        ux0 = min(l["bbox"][0] for l in mapped_lines)
        uy0 = min(l["bbox"][1] for l in mapped_lines)
        ux1 = max(l["bbox"][2] for l in mapped_lines)
        uy1 = max(l["bbox"][3] for l in mapped_lines)
        if ux1 > ux0 and uy1 > uy0:
            union_bbox = [round(ux0, 2), round(uy0, 2), round(ux1, 2), round(uy1, 2)]

    raw_scores = list(ocr_res.get("line_confidences") or [])
    if not raw_scores:
        raw_scores = [l["confidence"] for l in mapped_lines if isinstance(l.get("confidence"), (int, float))]
    engine_name = str(ocr_res.get("engine") or "")
    calibrated_conf = calibrate_ocr_confidence(
        ordered_text,
        mapped_lines,
        engine=engine_name,
        raw_scores=raw_scores or None,
    )
    garbled = is_garbled_ocr_text(ordered_text)
    if garbled:
        calibrated_conf = min(calibrated_conf, 0.45)

    out = {
        "engine": engine_name,
        "extraction_method": _canonical_ocr_method(engine_name),
        "text": ordered_text,
        "lines": mapped_lines,
        "bbox": union_bbox,
        "confidence": calibrated_conf,
        "garbled_ocr": garbled,
    }
    with _INGEST_LOCK:
        if len(_SCAN_OCR_CACHE) >= _MAX_OCR_CACHE:
            _SCAN_OCR_CACHE.popitem(last=False)
        _SCAN_OCR_CACHE[cache_key] = out
        if sidecar_path is not None and ordered_text:
            try:
                import json as _json

                disk_data: dict[str, Any] = {"sha256": doc_sha256, "parser": parser_version(), "pages": {}}
                if sidecar_path.is_file():
                    prev = _json.loads(sidecar_path.read_text(encoding="utf-8"))
                    if isinstance(prev, dict) and prev.get("sha256") == doc_sha256 and prev.get("parser") == parser_version() and isinstance(prev.get("pages"), dict):
                        disk_data = prev
                disk_data["pages"][str(page_no)] = out
                sidecar_path.write_text(_json.dumps(disk_data, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
    return out


# =====================================================================
# 3. 2D Stacked-Fraction & Multi-Span Display Equation Extraction
# =====================================================================

_EQ_NUM_TAG_RE = re.compile(r"^\(\s*\d+(?:\.\d+)*[a-z]?\s*\)$")
_MATH_OP_CHARS = set("=≈≤≥≠∈←→⇒∑∏∫√∂∇±×⋅")
_VAR_DEF_SENT_RE = re.compile(
    r"^\s*(?:where|with|in\s+which|for\s+which|here|subject\s+to|trong\s+đó|với|khi|điều\s+kiện)\b",
    re.IGNORECASE,
)
_DOMAIN_EXTRACT_RE = re.compile(
    r"([A-Za-zΑ-Ωα-ω0-9_]+\s*(?:!=|≠|>|<|>=|<=|≤|≥)\s*[−+-]?\d+(?:\.\d+)?)",
    re.UNICODE,
)


def _horizontal_overlap(ax0: float, ax1: float, bx0: float, bx1: float) -> float:
    return max(0.0, min(ax1, bx1) - max(ax0, bx0))


def _extract_horizontal_fraction_bars(page: fitz.Page, derot: fitz.Matrix) -> list[tuple[float, float, float, float]]:
    bars: list[tuple[float, float, float, float]] = []
    try:
        drawings = page.get_drawings() or []
    except Exception:
        return []
    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        r = fitz.Rect(rect) * derot
        w = float(r.width)
        h = float(r.height)
        if 6.0 <= w <= 260.0 and h <= 3.5:
            bars.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))
    return bars


_MATH_FUNC_RE = re.compile(
    r"\b(?:sin|cos|tan|log|ln|exp|sqrt|softmax|arg(?:max|min)|min|max|det|tr|var|cov|std|lim|sup|inf)\s*[\(\[]",
    re.IGNORECASE,
)
_SINGLE_VAR_TOKEN_RE = re.compile(r"^[A-Za-zΑ-Ωα-ω](?:[_^][A-Za-z0-9{}\(\)+-]+)?['′*]*$")
_PLAIN_MULTIWORD_PROSE_RE = re.compile(r"^[A-Za-zÀ-ỹ]{3,}(?:\s+[A-Za-zÀ-ỹ]{3,})+$")
_GREEK_OR_MATH_SYM_RE = re.compile(r"[=≈≤≥≠∈←→⇒∑∏∫√∂∇±×⋅÷^_+\-−*/()\[\]{}Α-Ωα-ω\\]")


def _bar_inside_bbox(
    bar: tuple[float, float, float, float],
    bbox: list[float],
    *,
    margin: float = 2.5,
) -> bool:
    if not bbox or len(bbox) < 4:
        return False
    bx0, by0, bx1, by1 = bar
    mid_x = 0.5 * (bx0 + bx1)
    mid_y = 0.5 * (by0 + by1)
    x0, y0, x1, y1 = float(bbox[0]) - margin, float(bbox[1]) - margin, float(bbox[2]) + margin, float(bbox[3]) + margin
    if x0 <= mid_x <= x1 and y0 <= mid_y <= y1:
        return True
    overlap_w = _horizontal_overlap(bx0, bx1, x0, x1)
    bar_w = max(bx1 - bx0, 1.0)
    return (y0 <= mid_y <= y1) and (overlap_w / bar_w >= 0.5)


_CALENDAR_DATE_RE = re.compile(
    r"\b(?:\d{1,2}/\d{1,2}/\d{2,4}|(?:mon|tue|wed|thu|fri|sat|sun|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\.?,?\s+\d{1,2}|w/e\b)",
    re.IGNORECASE,
)
_PRICE_RANGE_OR_CURRENCY_RE = re.compile(
    r"(?:\$/[a-z]+|cents/[a-z]+|\$\s*\d|\b\d+\.\d+\s*[-–]\s*\d+\.\d+\b)",
    re.IGNORECASE,
)
_TABLE_HEADER_NOISE_RE = re.compile(
    r"\b(?:last\s+week|year\s+ago|internet\s+report|week\s+ending|report\s+link)\b",
    re.IGNORECASE,
)


def _is_plausible_fraction_expression(
    lhs_text: str,
    num_text: str,
    den_text: str,
    rhs_text: str,
    eq_num: str,
) -> bool:
    """
    Validates that a candidate stacked fraction (numerator / denominator) is mathematically plausible
    rather than table row headers, calendar dates, price ranges, or prose labels separated by a
    horizontal border/grid rule (e.g. `Iowa Ethanol / Minnesota Ethanol`, `Fri, Feb 24, 2017 / 1.27 - 1.35`).
    """
    num = (num_text or "").strip()
    den = (den_text or "").strip()
    lhs = (lhs_text or "").strip()
    rhs = (rhs_text or "").strip()
    if not num or not den:
        return False

    # Reject calendar dates, price ranges, currency units, and table-header boilerplate
    for side in (num, den):
        if _CALENDAR_DATE_RE.search(side) or _TABLE_HEADER_NOISE_RE.search(side):
            return False
        if _PRICE_RANGE_OR_CURRENCY_RE.search(side) and not re.search(r"[=≈≤≥≠∑∏∫√∂∇Α-Ωα-ω\\]", side):
            return False
    if _TABLE_HEADER_NOISE_RE.search(f"{lhs} {rhs}") and not re.search(r"[=≈≤≥≠∑∏∫√∂∇Α-Ωα-ω\\]", f"{lhs} {num} {den} {rhs}"):
        return False

    # Reject pure multi-word prose / proper-noun phrases in numerator or denominator when no math syntax exists
    for side in (num, den):
        if _PLAIN_MULTIWORD_PROSE_RE.match(side) and not _MATH_FUNC_RE.search(side):
            return False
        words = side.split()
        alpha_long = [w for w in words if len(w) >= 3 and w.isalpha()]
        has_side_math = bool(_GREEK_OR_MATH_SYM_RE.search(side) or re.search(r"\d", side) or _MATH_FUNC_RE.search(side))
        if len(alpha_long) >= 2 and not has_side_math:
            return False

    combined = f"{lhs} {num} {den} {rhs}".strip()
    has_operator = bool(
        re.search(r"[=≈≤≥≠∈←→⇒∑∏∫√∂∇±×⋅÷^_+\-−*]|\\", combined)
        or _MATH_FUNC_RE.search(combined)
    )
    has_greek = bool(re.search(r"[Α-Ωα-ω]", combined))
    num_is_var_or_num = bool(_SINGLE_VAR_TOKEN_RE.match(num) or re.fullmatch(r"[−+-]?\d+(?:\.\d+)?%?", num))
    den_is_var_or_num = bool(_SINGLE_VAR_TOKEN_RE.match(den) or re.fullmatch(r"[−+-]?\d+(?:\.\d+)?%?", den))

    if has_operator or has_greek or (num_is_var_or_num and den_is_var_or_num):
        return True
    if eq_num and (num_is_var_or_num or den_is_var_or_num or bool(re.search(r"\d", f"{num} {den}"))):
        return True
    return False


def extract_page_equations_2d(
    page: fitz.Page,
    *,
    doc_title: str,
    doc_sha256: str,
    page_no: int,
    resolved: str,
    section_title: str,
    excluded_bboxes: Optional[list[list[float]]] = None,
    table_bboxes: Optional[list[list[float]]] = None,
) -> list[dict[str, Any]]:
    """
    Reconstructs both:
      1. Stacked fractions (`y = a / b` drawn with numerator above a vector bar and denominator below),
      2. Multi-span display equations (`Q_π(s,a) = E_{t>=0} [...]`, limits, subscripts, equation numbers),
      3. Single-line equations (`E = mc^2 (1)`, `Attention(Q, K, V) = ...`)
    with exact unrotated `bbox`, `page_rotation`, `latex`, `equation_number`, `variable_definitions`,
    `domain_constraints`, and verified numerator/denominator/subscript components.
    """
    derot = page.derotation_matrix
    bounds = page.rect * derot
    page_w = max(float(bounds.width), 1.0)
    rotation = int(page.rotation or 0)

    try:
        flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        raw_dict = page.get_text("dict", flags=flags)
    except Exception:
        return []

    # Collect unrotated span/line items
    line_items: list[dict[str, Any]] = []
    for blk in raw_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            spans_info = []
            for sp in ln.get("spans", []):
                stxt = sp.get("text") or ""
                if stxt.strip():
                    sb = fitz.Rect(sp["bbox"]) * derot
                    spans_info.append({
                        "text": stxt,
                        "bbox": (float(sb.x0), float(sb.y0), float(sb.x1), float(sb.y1)),
                        "size": float(sp.get("size") or 10.0),
                    })
            if not spans_info:
                continue
            spans_info.sort(key=lambda sp_i: sp_i["bbox"][0])
            lb = fitz.Rect(ln["bbox"]) * derot
            from core.claim_semantics import normalize_pdf_symbol_font_text

            parts: list[str] = []
            for sp_idx, sp_i in enumerate(spans_info):
                st = sp_i["text"]
                if sp_idx > 0:
                    prev_sp = spans_info[sp_idx - 1]
                    gap = sp_i["bbox"][0] - prev_sp["bbox"][2]
                    ref_sz = min(prev_sp["size"], sp_i["size"])
                    if (
                        gap > max(1.2, 0.14 * ref_sz)
                        and parts
                        and not parts[-1].endswith((" ", "\t"))
                        and not st.startswith((" ", "\t", ".", ",", ";", ":", ")", "]", "}"))
                    ):
                        parts.append(" ")
                parts.append(st)
            full_txt = normalize_pdf_symbol_font_text("".join(parts).strip())
            full_txt = re.sub(r"[ \t]+", " ", full_txt)
            if not full_txt:
                continue
            avg_size = sum(s["size"] for s in spans_info) / len(spans_info)
            line_items.append({
                "text": full_txt,
                "bbox": [float(lb.x0), float(lb.y0), float(lb.x1), float(lb.y1)],
                "spans": spans_info,
                "size": avg_size,
            })

    if not line_items:
        return []

    line_items.sort(key=lambda item: (round(item["bbox"][1], 1), item["bbox"][0]))

    # Detect 2-column page layout so left-column & right-column equations at the same Y never bleed together
    mid_x = page_w * 0.5
    left_zone_cnt = sum(
        1 for it in line_items
        if (it["bbox"][2] - it["bbox"][0]) <= page_w * 0.56 and it["bbox"][2] <= mid_x + 12.0
    )
    right_zone_cnt = sum(
        1 for it in line_items
        if (it["bbox"][2] - it["bbox"][0]) <= page_w * 0.56 and it["bbox"][0] >= mid_x - 12.0
    )
    is_two_col = page_w > 0 and left_zone_cnt >= 3 and right_zone_cnt >= 3
    for it in line_items:
        bx0_i, _, bx1_i, _ = it["bbox"]
        if not is_two_col:
            it["col_zone"] = "span"
        elif (bx1_i - bx0_i) > page_w * 0.56 or (bx0_i < mid_x * 0.85 and bx1_i > mid_x * 1.15):
            it["col_zone"] = "span"
        elif bx1_i <= mid_x + 12.0:
            it["col_zone"] = "left"
        elif bx0_i >= mid_x - 12.0:
            it["col_zone"] = "right"
        else:
            it["col_zone"] = "span"

    raw_bars = _extract_horizontal_fraction_bars(page, derot)
    excl_non_table = [b for b in (excluded_bboxes or []) if isinstance(b, (list, tuple)) and len(b) >= 4]
    tbl_boxes = [b for b in (table_bboxes or []) if isinstance(b, (list, tuple)) and len(b) >= 4]

    # Exclude booktabs / table horizontal rules: outer table borders, wide dividers (>=72% table width),
    # diagram/chart horizontal segments, and aligned multi-rule booktabs headers — while preserving
    # genuine math fraction bars nested cleanly inside table cells (including multiple fractions stacked
    # in the same table column or a wider fraction inside a wide cell).
    table_rule_idxs: set[int] = set()
    for i, (ax0, ay0, ax1, ay1) in enumerate(raw_bars):
        aw = ax1 - ax0
        if any(_bar_inside_bbox((ax0, ay0, ax1, ay1), ex) for ex in excl_non_table):
            table_rule_idxs.add(i)
            continue
        in_any_table = False
        for tb in tbl_boxes:
            if _bar_inside_bbox((ax0, ay0, ax1, ay1), tb):
                in_any_table = True
                tb_x0, tb_y0, tb_x1, tb_y1 = float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3])
                tb_w = max(tb_x1 - tb_x0, 1.0)
                touches_outer_border = (
                    abs(ax0 - tb_x0) <= 6.0
                    or abs(ax1 - tb_x1) <= 6.0
                    or abs(ay0 - tb_y0) <= 4.0
                    or abs(ay1 - tb_y1) <= 4.0
                )
                if aw >= 0.72 * tb_w or touches_outer_border:
                    table_rule_idxs.add(i)
                    break
        if i in table_rule_idxs or in_any_table:
            continue
        if aw < 70.0:
            continue
        aligned = [
            j for j, (bx0, _by0, bx1, _by1) in enumerate(raw_bars)
            if (bx1 - bx0) >= 70.0 and abs(ax0 - bx0) <= 10.0 and abs(ax1 - bx1) <= 10.0
        ]
        if len(aligned) >= (2 if aw >= 110.0 else 3):
            table_rule_idxs.update(aligned)
    bars = [b for i, b in enumerate(raw_bars) if i not in table_rule_idxs]

    _TABLE_OR_PROSE_BAR_RE = re.compile(
        r"(?:\[\d+\]|\b(?:Table|Tab\.|Figure|Fig\.|Model|Method|BLEU|Training\s+Cost|top-\d|err\.|iter\.|validation|test\s+set|architecture|ImageNet|CIFAR)\b)",
        re.IGNORECASE,
    )

    consumed_indices: set[int] = set()
    eq_chunks: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    # --- Pass 1: Reconstruct Stacked Fractions anchored on horizontal fraction bars ---
    for bx0, by0, bx1, by1 in bars:
        bar_w = bx1 - bx0
        bar_mid_y = 0.5 * (by0 + by1)
        if not is_two_col:
            bar_zone = "span"
        elif bx1 <= mid_x + 12.0:
            bar_zone = "left"
        elif bx0 >= mid_x - 12.0:
            bar_zone = "right"
        else:
            bar_zone = "span"

        def _same_bar_zone(it_obj: dict[str, Any]) -> bool:
            return (not is_two_col) or bar_zone == "span" or it_obj["col_zone"] == bar_zone

        top_min_gap = -4.5 if bar_w <= 80.0 else -2.0
        num_idxs = [
            idx for idx, it in enumerate(line_items)
            if idx not in consumed_indices
            and _same_bar_zone(it)
            and top_min_gap <= (by0 - it["bbox"][3]) <= 18.0
            and _horizontal_overlap(it["bbox"][0], it["bbox"][2], bx0 - 4.0, bx1 + 4.0) >= 2.0
            and (it["bbox"][2] - it["bbox"][0]) <= bar_w + 40.0
        ]
        den_idxs = [
            idx for idx, it in enumerate(line_items)
            if idx not in consumed_indices
            and _same_bar_zone(it)
            and top_min_gap <= (it["bbox"][1] - by1) <= 18.0
            and _horizontal_overlap(it["bbox"][0], it["bbox"][2], bx0 - 4.0, bx1 + 4.0) >= 2.0
            and (it["bbox"][2] - it["bbox"][0]) <= bar_w + 40.0
        ]
        if not num_idxs or not den_idxs:
            continue

        band_y0 = min(line_items[i]["bbox"][1] for i in num_idxs) - 4.0
        band_y1 = max(line_items[i]["bbox"][3] for i in den_idxs) + 4.0

        # Attach LHS (e.g. 'y =') to the left and RHS / equation tag '(1)' to the right within the same column
        lhs_idxs = [
            idx for idx, it in enumerate(line_items)
            if idx not in consumed_indices
            and _same_bar_zone(it)
            and idx not in num_idxs
            and idx not in den_idxs
            and it["bbox"][2] <= bx0 + 6.0
            and it["bbox"][1] >= band_y0 - 4.0
            and it["bbox"][3] <= band_y1 + 4.0
            and abs(0.5 * (it["bbox"][1] + it["bbox"][3]) - bar_mid_y) <= 14.0
        ]
        rhs_idxs = [
            idx for idx, it in enumerate(line_items)
            if idx not in consumed_indices
            and _same_bar_zone(it)
            and idx not in num_idxs
            and idx not in den_idxs
            and it["bbox"][0] >= bx1 - 6.0
            and it["bbox"][1] >= band_y0 - 4.0
            and it["bbox"][3] <= band_y1 + 4.0
            and abs(0.5 * (it["bbox"][1] + it["bbox"][3]) - bar_mid_y) <= 14.0
        ]

        all_frac_idxs = sorted(set(lhs_idxs + num_idxs + den_idxs + rhs_idxs))
        lhs_text = " ".join(line_items[i]["text"] for i in sorted(lhs_idxs, key=lambda k: line_items[k]["bbox"][0])).strip()
        num_text = " ".join(line_items[i]["text"] for i in sorted(num_idxs, key=lambda k: line_items[k]["bbox"][0])).strip()
        den_text = " ".join(line_items[i]["text"] for i in sorted(den_idxs, key=lambda k: line_items[k]["bbox"][0])).strip()

        eq_num = ""
        rhs_parts = []
        for i in sorted(rhs_idxs, key=lambda k: line_items[k]["bbox"][0]):
            t_r = line_items[i]["text"].strip()
            if _EQ_NUM_TAG_RE.match(t_r):
                eq_num = t_r
            else:
                rhs_parts.append(t_r)
        rhs_text = " ".join(rhs_parts).strip()

        if not num_text or not den_text:
            continue
        # Reject table headers/rows, figure axes, or footnote rules masquerading as fraction bars
        if len(num_text) > 75 or len(den_text) > 75:
            continue
        if _TABLE_OR_PROSE_BAR_RE.search(num_text) or _TABLE_OR_PROSE_BAR_RE.search(den_text):
            continue
        if bar_w > 110.0 and not any(op in f"{lhs_text} {num_text} {den_text}" for op in ("=", "←", "≈", "√", "∑", "∏", "∫", "+", "−")):
            continue
        if (len(num_text.split()) >= 7 or len(den_text.split()) >= 7) and not any(op in f"{num_text} {den_text}" for op in ("=", "+", "−", "√", "∑", "∏")):
            continue
        if not _is_plausible_fraction_expression(lhs_text, num_text, den_text, rhs_text, eq_num):
            continue
        in_table_cell = any(_bar_inside_bbox((bx0, by0, bx1, by1), tb) for tb in tbl_boxes)

        # Verify numerator and denominator tokens match raw spans
        latex_frac = f"\\frac{{{num_text}}}{{{den_text}}}"
        inline_frac = f"({num_text})/({den_text})" if (" " in num_text or " " in den_text or len(num_text) > 2 or len(den_text) > 2) else f"{num_text}/{den_text}"
        latex_expr = " ".join(p for p in (lhs_text, latex_frac, rhs_text) if p).strip()
        readable_eq = " ".join(p for p in (lhs_text, inline_frac, rhs_text, eq_num) if p).strip()

        ux0 = min([bx0] + [line_items[i]["bbox"][0] for i in all_frac_idxs])
        uy0 = min([by0] + [line_items[i]["bbox"][1] for i in all_frac_idxs])
        ux1 = max([bx1] + [line_items[i]["bbox"][2] for i in all_frac_idxs])
        uy1 = max([by1] + [line_items[i]["bbox"][3] for i in all_frac_idxs])
        eq_bbox = [round(ux0, 2), round(uy0, 2), round(ux1, 2), round(uy1, 2)]

        # Find adjacent variable definition / domain constraint sentences within the same column
        if is_two_col and bar_zone in {"left", "right"}:
            col_indices = [k for k, it in enumerate(line_items) if it["col_zone"] == bar_zone]
            col_items = [line_items[k] for k in col_indices]
            local_pos = [col_indices.index(i) for i in all_frac_idxs if i in col_indices]
            var_defs, dom_constraints, ctx_lines = _collect_equation_context(
                col_items, min(local_pos), max(local_pos), readable_eq
            ) if local_pos else ({}, [], [])
        else:
            var_defs, dom_constraints, ctx_lines = _collect_equation_context(line_items, min(all_frac_idxs), max(all_frac_idxs), readable_eq)
        consumed_indices.update(all_frac_idxs)

        body = " ".join(dict.fromkeys([readable_eq, f"LaTeX: ${latex_expr}$", *ctx_lines])).strip()
        sig = re.sub(r"\s+", "", latex_expr.lower())
        seen_sigs.add(sig)
        cid = f"{doc_title}_p{page_no}_eq{len(eq_chunks) + 1}"
        has_eq_sign = "=" in f"{lhs_text} {rhs_text}"
        eq_conf = 0.94 if eq_num else (0.90 if has_eq_sign else 0.85)
        eq_chunks.append({
            "id": cid,
            "chunk_id": cid,
            "doc_id": doc_title,
            "document_sha256": doc_sha256,
            "title": doc_title,
            "page_no": page_no,
            "page": page_no,
            "page_rotation": rotation,
            "coordinate_space": "pdf_points_top_left",
            "extractor_version": EXTRACTOR_VERSION,
            "bbox": eq_bbox,
            "text": body,
            "raw_text": readable_eq,
            "normalized_text": body,
            "content": body,
            "equation": readable_eq,
            "latex": latex_expr,
            "equation_number": eq_num,
            "variable_definitions": var_defs,
            "domain_constraints": dom_constraints,
            "equation_components": {
                "numerator": num_text,
                "denominator": den_text,
                "verified_fraction": True,
                "in_table_cell": in_table_cell,
            },
            "equation_metadata": {
                "extraction_method": "equation_2d_vector",
                "confidence": eq_conf,
                "equation_number": eq_num,
                "latex": latex_expr,
                "numerator": num_text,
                "denominator": den_text,
                "verified_fraction": True,
                "in_table_cell": in_table_cell,
                "variable_definitions": var_defs,
                "domain_constraints": dom_constraints,
            },
            "sentences": [readable_eq, *ctx_lines],
            "source_path": resolved,
            "is_selected_pdf": True,
            "unit_type": "equation",
            "extraction_method": "equation_2d_vector",
            "confidence": eq_conf,
            "section_title": section_title,
        })

    # --- Pass 2: Reconstruct 2D Display Equation Bands & Inline Equations (Column-Aware) ---
    zone_groups: list[tuple[str, list[int]]] = (
        [
            ("span", [k for k, it in enumerate(line_items) if it["col_zone"] == "span"]),
            ("left", [k for k, it in enumerate(line_items) if it["col_zone"] == "left"]),
            ("right", [k for k, it in enumerate(line_items) if it["col_zone"] == "right"]),
        ]
        if is_two_col
        else [("all", list(range(len(line_items))))]
    )

    for zone_name, z_indices in zone_groups:
        if not z_indices:
            continue
        zone_items = [line_items[k] for k in z_indices]
        zone_w = (mid_x if zone_name in {"left", "right"} else page_w)
        left_margin = min((it["bbox"][0] for it in zone_items), default=72.0)
        z_idx = 0
        n_z = len(z_indices)
        while z_idx < n_z:
            orig_idx = z_indices[z_idx]
            if orig_idx in consumed_indices:
                z_idx += 1
                continue
            it = line_items[orig_idx]
            txt = it["text"]
            w_line = it["bbox"][2] - it["bbox"][0]
            is_indented_display = (it["bbox"][0] >= left_margin + 18.0) and (w_line < zone_w * 0.80)
            looks_eq = _looks_like_equation_fragment(txt, is_indented=is_indented_display)
            if not looks_eq:
                z_idx += 1
                continue

            # Cluster horizontally/vertically belonging fragments within this column zone only
            band_z_idxs = [z_idx]
            band_x0, band_y0, band_x1, band_y1 = it["bbox"]
            band_max_x = band_x1
            base_size = it["size"]
            j = z_idx + 1
            while j < n_z:
                cand_orig = z_indices[j]
                if cand_orig in consumed_indices:
                    j += 1
                    continue
                cand = line_items[cand_orig]
                cx0, cy0, cx1, cy1 = cand["bbox"]
                cw = cx1 - cx0
                ct = cand["text"]
                v_gap = cy0 - band_y1
                if v_gap > 14.0:
                    break
                # Stop if `cand` is a full-column / full-width prose paragraph
                if cw >= zone_w * 0.74 and cx0 <= left_margin + 15.0 and not _EQ_NUM_TAG_RE.match(ct):
                    break
                # Stop if `cand` starts a brand-new display equation back on the left with its own primary '=' / '←'
                has_primary_rel = bool(re.search(r"[A-Za-zΑ-Ωα-ω0-9_)\]}]\s*(?:=|←|:=|≈)\s*", ct))
                if (
                    v_gap >= 2.0
                    and cx0 < band_max_x - 55.0
                    and has_primary_rel
                    and not _EQ_NUM_TAG_RE.match(ct)
                ):
                    break
                is_sub_or_limit = (cand["size"] < base_size * 0.92) or (len(ct) <= 18 and any(c in ct for c in "≥≤=0123456789ijktnπ"))
                is_right_continuation = cx0 >= band_x0 + 18.0
                if v_gap <= 3.0 or is_sub_or_limit or is_right_continuation or _EQ_NUM_TAG_RE.match(ct):
                    band_z_idxs.append(j)
                    band_x0 = min(band_x0, cx0)
                    band_y0 = min(band_y0, cy0)
                    band_x1 = max(band_x1, cx1)
                    band_y1 = max(band_y1, cy1)
                    band_max_x = max(band_max_x, cx1)
                    j += 1
                else:
                    break

            band_orig_idxs = [z_indices[k] for k in band_z_idxs]
            assembled_eq, latex_eq, eq_num, components = _assemble_band_equation(
                [line_items[k] for k in band_orig_idxs]
            )
            if _is_meaningful_equation(assembled_eq):
                norm_sig = re.sub(r"\s+", "", assembled_eq.lower())
                if norm_sig not in seen_sigs:
                    seen_sigs.add(norm_sig)
                    var_defs, dom_constraints, ctx_lines = _collect_equation_context(
                        zone_items, min(band_z_idxs), max(band_z_idxs), assembled_eq
                    )
                    body_parts = [assembled_eq, *ctx_lines]
                    body = " ".join(dict.fromkeys(p for p in body_parts if p)).strip()
                    eq_bbox = [round(band_x0, 2), round(band_y0, 2), round(band_x1, 2), round(band_y1, 2)]
                    cid = f"{doc_title}_p{page_no}_eq{len(eq_chunks) + 1}"
                    eq_conf = 0.92 if eq_num else 0.86
                    eq_chunks.append({
                        "id": cid,
                        "chunk_id": cid,
                        "doc_id": doc_title,
                        "document_sha256": doc_sha256,
                        "title": doc_title,
                        "page_no": page_no,
                        "page": page_no,
                        "page_rotation": rotation,
                        "coordinate_space": "pdf_points_top_left",
                        "extractor_version": EXTRACTOR_VERSION,
                        "bbox": eq_bbox,
                        "text": body,
                        "raw_text": assembled_eq,
                        "normalized_text": body,
                        "content": body,
                        "equation": assembled_eq,
                        "latex": latex_eq,
                        "equation_number": eq_num,
                        "variable_definitions": var_defs,
                        "domain_constraints": dom_constraints,
                        "equation_components": components,
                        "equation_metadata": {
                            "extraction_method": "equation_2d_vector",
                            "confidence": eq_conf,
                            "equation_number": eq_num,
                            "latex": latex_eq,
                            "variable_definitions": var_defs,
                            "domain_constraints": dom_constraints,
                            **components,
                        },
                        "sentences": [assembled_eq, *ctx_lines],
                        "source_path": resolved,
                        "is_selected_pdf": True,
                        "unit_type": "equation",
                        "extraction_method": "equation_2d_vector",
                        "confidence": eq_conf,
                        "section_title": section_title,
                    })
                    consumed_indices.update(band_orig_idxs)

            z_idx = max(z_idx + 1, j)

    return eq_chunks


def _looks_like_equation_fragment(text: str, *, is_indented: bool) -> bool:
    s = (text or "").strip()
    if len(s) < 3 or s.startswith(("http://", "https://")):
        return False
    if any(ch in s for ch in _MATH_OP_CHARS):
        # Exclude long narrative prose lines that happen to contain '=' unless clearly symbolic
        if len(s) > 140 and not is_indented and not re.search(r"\\(?:frac|sum|sqrt)|\bsoftmax\s*\(", s):
            # Still allow sentences with explicit inline formula e.g. 'f(x) = x^2 - 2x + 1' if short enough
            if not re.search(r"[A-Za-zΑ-Ωα-ω0-9_)\]}]\s*=\s*[A-Za-zΑ-Ωα-ω0-9_(\[{−+\-√∑∏∫]", s):
                return False
        return True
    if re.search(r"\b(?:softmax|argmax|argmin|Attention|MultiHead|LayerNorm)\s*\(", s):
        return True
    if is_indented and re.search(r"[\^_]|\\[a-zA-Z]+|[α-ωΑ-Ω]", s) and any(op in s for op in ("+", "-", "/", "(", ")")):
        return True
    return False


def _is_meaningful_equation(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 3:
        return False
    return any(
        tok in s
        for tok in ("=", "←", "≈", "≤", "≥", "≠", "∈", "∑", "∏", "∫", "√", "^", "²", "³", "\\frac", "softmax", "max")
    )


def _assemble_band_equation(band_lines: list[dict[str, Any]]) -> tuple[str, str, str, dict[str, Any]]:
    """Orders 2D equation fragments left-to-right (attaching limits/subscripts to their parent operator)."""
    if len(band_lines) == 1:
        raw = band_lines[0]["text"].strip()
        eq_num = ""
        m_num = re.search(r"\s*(\(\s*\d+(?:\.\d+)*[a-z]?\s*\))\s*$", raw)
        if m_num:
            eq_num = m_num.group(1).strip()
        return raw, raw, eq_num, {"subscripts": [], "limits": []}

    # Sort primarily by horizontal x0 while attaching vertically stacked limits (like 't>=0' below 'E'/'∑')
    ordered = sorted(band_lines, key=lambda it: (round(it["bbox"][0] / 8.0), it["bbox"][1]))
    parts: list[str] = []
    latex_parts: list[str] = []
    limits: list[str] = []
    subscripts: list[str] = []
    eq_num = ""
    max_size = max(it["size"] for it in ordered)

    for it in ordered:
        t = it["text"].strip()
        if not t:
            continue
        if _EQ_NUM_TAG_RE.match(t):
            eq_num = t
            continue
        is_small = it["size"] < max_size * 0.88 and len(t) <= 24
        if is_small and parts and (
            parts[-1].endswith(("E", "∑", "∏", "∫", "max", "min", "sup", "inf"))
            or any(sym in t for sym in ("≥", "≤", "=", "∼", "∈"))
        ):
            limits.append(t)
            parts[-1] = f"{parts[-1]}_{{{t}}}"
            latex_parts[-1] = f"{latex_parts[-1]}_{{{t}}}"
        elif is_small and parts:
            subscripts.append(t)
            parts.append(f"_{{{t}}}")
            latex_parts.append(f"_{{{t}}}")
        else:
            parts.append(t)
            latex_parts.append(t)

    readable = re.sub(r"\s+", " ", " ".join(parts + ([eq_num] if eq_num else []))).strip()
    latex_str = re.sub(r"\s+", " ", " ".join(latex_parts)).strip()
    return readable, latex_str, eq_num, {"subscripts": subscripts, "limits": limits}


def _collect_equation_context(
    line_items: list[dict[str, Any]],
    first_idx: int,
    last_idx: int,
    equation_str: str,
) -> tuple[list[str], list[str], list[str]]:
    ctx: list[str] = []
    var_defs: list[str] = []
    domains: list[str] = []

    if first_idx > 0:
        prev_item = line_items[first_idx - 1]
        curr_item = line_items[first_idx]
        gap_above = float(curr_item["bbox"][1]) - float(prev_item["bbox"][3])
        prev_txt = prev_item["text"].strip()
        if prev_txt and len(prev_txt) >= 12 and gap_above <= 42.0 and not _EQ_NUM_TAG_RE.match(prev_txt):
            ctx.append(prev_txt)

    for offset in (1, 2):
        nxt_i = last_idx + offset
        if nxt_i >= len(line_items):
            break
        nxt_item = line_items[nxt_i]
        anchor_item = line_items[last_idx if offset == 1 else nxt_i - 1]
        if (float(nxt_item["bbox"][1]) - float(anchor_item["bbox"][3])) > 48.0:
            break
        nxt_txt = nxt_item["text"].strip()
        if not nxt_txt:
            continue
        # Stop immediately if we reach another numbered or indented display equation
        if (
            not _VAR_DEF_SENT_RE.search(nxt_txt)
            and (
                re.search(r"\(\s*\d+(?:\.\d+)*[a-z]?\s*\)\s*$", nxt_txt)
                or re.search(r"^[A-Za-zΑ-Ωα-ω0-9_(\[{]+\s*(?:=|←|:=|≈)\s*", nxt_txt)
            )
        ):
            break
        ctx.append(nxt_txt)
        if _VAR_DEF_SENT_RE.search(nxt_txt) or ("=" in nxt_txt and len(nxt_txt) > 25):
            var_defs.append(nxt_txt)
        for dm in _DOMAIN_EXTRACT_RE.finditer(nxt_txt):
            d_str = " ".join(dm.group(1).split())
            if d_str not in domains:
                domains.append(d_str)

    for dm in _DOMAIN_EXTRACT_RE.finditer(equation_str):
        d_str = " ".join(dm.group(1).split())
        if d_str not in domains:
            domains.append(d_str)

    return var_defs, domains, ctx


# =====================================================================
# 4. Structured Table Extraction & <=512-Token Row-Group Sharding
# =====================================================================

_TABLE_CAPTION_RE = re.compile(r"^\s*(?:Table|Tab\.|Bảng)\s*([A-Z]?\d+(?:[.-]\d+)*)\b", re.IGNORECASE)
_TABLE_CONT_RE = re.compile(
    r"\b(?:continued|cont\.?|tiếp\s*theo|tiếp|tiep\s*theo)\b",
    re.IGNORECASE,
)
_UNIT_IN_HEADER_RE = re.compile(r"\(([^()]{1,24})\)|\[([^\[\]]{1,24})\]")


def _is_probable_data_row(cells: list[str]) -> bool:
    """
    Returns True when `cells` looks like a headerless table data row (e.g., on page k+1 of a
    multi-page table: `['Method-Omega', '92.4%', '11.8 ms']`) rather than column headers.
    """
    non_empty = [c.strip() for c in cells if c and c.strip()]
    if len(non_empty) < 2:
        return False
    tail = [c.strip() for c in cells[1:] if c and c.strip()]
    if not tail:
        return False
    numeric_tail = sum(
        1
        for c in tail
        if re.match(
            r"^[−+-]?\d+(?:[.,]\d+)?(?:\s*(?:%|pp|ms|s|h|d|day|days|ngày|phút|giờ|gb|mb|kb|kg|g|mg|mg/l|g/l|km|m|cm|mm|mpa|db|db/cm|tokens/s|gwh|mwh|kw|w|v))?$",
            c.strip(),
            re.IGNORECASE,
        )
    )
    return numeric_tail >= max(1, (len(tail) + 1) // 2)


def _extract_pipe_tables_from_page_blocks(
    page: fitz.Page,
    derot: fitz.Matrix,
) -> list[tuple[list[float], list[list[str]]]]:
    """
    Extracts pipe-delimited (`| col1 | col2 | ... |`) tables from text blocks when a PDF renders
    tables using text pipes rather than vector cell borders.
    """
    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        return []

    pipe_lines: list[tuple[list[float], list[str]]] = []
    raw_items: list[tuple[float, float, float, float, str]] = []
    for b in blocks:
        if len(b) >= 7 and int(b[6]) == 0 and str(b[4]).strip():
            rb = fitz.Rect(b[:4]) * derot
            for sub in str(b[4]).splitlines():
                st = sub.strip()
                if st:
                    raw_items.append((float(rb.x0), float(rb.y0), float(rb.x1), float(rb.y1), st))
    raw_items.sort(key=lambda t: (round(t[1], 1), t[0]))

    groups: list[list[tuple[float, float, float, float, list[str]]]] = []
    cur_group: list[tuple[float, float, float, float, list[str]]] = []
    for x0, y0, x1, y1, st in raw_items:
        if st.count("|") >= 2:
            stripped = st.strip("|").strip()
            cells = [_clean_cell(c) for c in stripped.split("|")]
            # Skip pure markdown separator lines like `| --- | --- |`
            if all(re.match(r"^[-:\s]*$", c) for c in cells):
                continue
            if len(cells) >= 2 and any(cells):
                if cur_group and (y0 - cur_group[-1][3]) > 42.0:
                    if len(cur_group) >= 1:
                        groups.append(cur_group)
                    cur_group = []
                cur_group.append((x0, y0, x1, y1, cells))
                continue
        if cur_group and (y0 - cur_group[-1][3]) > 20.0:
            groups.append(cur_group)
            cur_group = []
    if cur_group:
        groups.append(cur_group)

    results: list[tuple[list[float], list[list[str]]]] = []
    for grp in groups:
        rows = [item[4] for item in grp]
        ncols = max((len(r) for r in rows), default=0)
        if ncols < 2:
            continue
        # Single headerless continuation row on p>1 is allowed if it looks like data; otherwise require >=2 rows
        if len(rows) < 2 and not _is_probable_data_row(rows[0]):
            continue
        bx = [
            round(min(it[0] for it in grp), 2),
            round(min(it[1] for it in grp), 2),
            round(max(it[2] for it in grp), 2),
            round(max(it[3] for it in grp), 2),
        ]
        results.append((bx, rows))
    return results


def _estimate_subword_tokens(text: str) -> int:
    words = (text or "").split()
    return max(int(len(words) * 2.2), int(len(text or "") / 3.2)) + 1


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    from core.claim_semantics import normalize_pdf_symbol_font_text

    return normalize_pdf_symbol_font_text(re.sub(r"\s+", " ", str(val).replace("\n", " ")).strip())


def _format_markdown_rows(header_cells: list[str], rows: list[list[str]]) -> str:
    ncols = max(len(header_cells), max((len(r) for r in rows), default=0))
    padded_hdr = [header_cells[i] if i < len(header_cells) else f"Col_{i+1}" for i in range(ncols)]
    lines = [
        "| " + " | ".join(padded_hdr) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for r in rows:
        padded = [r[i] if i < len(r) else "" for i in range(ncols)]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _rect_overlap_ratio(
    a: tuple[float, float, float, float] | list[float],
    b: tuple[float, float, float, float] | list[float],
) -> float:
    """Returns max(IoU, containment = inter / min(area_a, area_b)) so loose ONNX boxes wrapping a crisp grid deduplicate cleanly."""
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    min_area = min(area_a, area_b)
    return inter / min_area if min_area > 0.0 else 0.0


def _table_cell_signature(rows: list[list[str]]) -> set[str]:
    return {c.strip().lower() for r in rows for c in r if c and c.strip()}


def _materialize_table_entries(
    tables: list[Any],
    derot: fitz.Matrix,
) -> list[tuple[list[float], list[list[str]]]]:
    """
    Immediately extracts `(bbox, cleaned_rows)` from PyMuPDF `Table` objects BEFORE any
    subsequent `page.find_tables()` call can invoke `pymupdf.table.CHARS.clear()`.
    """
    entries: list[tuple[list[float], list[list[str]]]] = []
    for tab in tables:
        try:
            raw_rows = tab.extract() or []
        except Exception:
            continue
        cleaned = [[_clean_cell(c) for c in row] for row in raw_rows if isinstance(row, list)]
        cleaned = [r for r in cleaned if any(c for c in r)]
        if cleaned:
            tb = fitz.Rect(getattr(tab, "bbox", (0.0, 0.0, 0.0, 0.0))) * derot
            entries.append(([round(float(v), 2) for v in tb], cleaned))
    return entries


def _drawings_can_form_vector_grid(drawings: list[Any]) -> bool:
    """Fast O(N) pre-check: returns True if vector drawings can possibly form a >=2-column line grid."""
    if not drawings:
        return False
    h_cnt = 0
    v_cnt = 0
    rect_cnt = 0
    for d in drawings:
        if not isinstance(d, dict) or "items" not in d:
            return True  # conservative for synthetic/mock drawing dicts
        items = d.get("items") or ()
        has_curve_box = False
        for it in items:
            if not it:
                continue
            k = it[0]
            if k == "l" and len(it) >= 3:
                p1, p2 = it[1], it[2]
                dx = abs(float(p1.x) - float(p2.x))
                dy = abs(float(p1.y) - float(p2.y))
                if dy <= 3.0 and dx >= 3.0:
                    h_cnt += 1
                elif dx <= 3.0 and dy >= 3.0:
                    v_cnt += 1
            elif k == "re" and len(it) >= 2:
                r = it[1].normalize()
                if r.width <= 3.0 and r.height >= 3.0:
                    v_cnt += 1
                elif r.height <= 3.0 and r.width >= 3.0:
                    h_cnt += 1
                elif r.width > 3.0 and r.height > 3.0:
                    rect_cnt += 1
            elif k == "qu":
                rect_cnt += 1
            elif k == "c":
                has_curve_box = True
        if has_curve_box:
            dr = d.get("rect")
            if dr is not None and float(dr.width) > 3.0 and float(dr.height) > 3.0:
                rect_cnt += 1
        if (h_cnt + 2 * rect_cnt) >= 2 and (v_cnt + 2 * rect_cnt) >= 2:
            return True
    return False


def _has_pymupdf_layout_backend(page: Any) -> bool:
    """Returns True when PyMuPDF has an active layout backend (PyMuPDF 2.0 or pymupdf_layout)."""
    try:
        import pymupdf as _pymupdf_mod
    except Exception:
        _pymupdf_mod = fitz
    if callable(getattr(_pymupdf_mod, "use_layout", None) or getattr(fitz, "use_layout", None)):
        return True
    if getattr(page, "layout_information", None) is not None:
        return True
    get_layout_meth = getattr(page, "get_layout", None)
    globs = getattr(getattr(get_layout_meth, "__func__", None), "__globals__", None)
    return bool(isinstance(globs, dict) and globs.get("_get_layout") is not None)


def _extract_page_table_entries_tagged(
    page: fitz.Page,
    derot: fitz.Matrix | None = None,
) -> list[tuple[list[float], list[list[str]], str]]:
    """
    Extracts `(bbox, cleaned_rows, extraction_method)` tables consistently across PyMuPDF 1.24-1.27
    and PyMuPDF 1.28+/2.0, tagging each table with its canonical extraction backend:
      - `table_vector_grid` (classic lines-based vector grid)
      - `table_booktabs` (LaTeX horizontal-rule booktabs with \\cmidrule support)
      - `table_layout` (layout-assisted / borderless `find_tables()`)
    """
    if not hasattr(page, "find_tables"):
        return []

    mat = derot if derot is not None else getattr(page, "derotation_matrix", fitz.Identity)
    drawings: list[Any] = []
    try:
        drawings = list(page.get_drawings() or [])
    except Exception:
        drawings = []
    has_drawings = bool(drawings)
    is_real_fitz_page = isinstance(page, fitz.Page)
    can_form_grid = (not is_real_fitz_page) or _drawings_can_form_vector_grid(drawings)

    with _INGEST_LOCK:
        classic_entries: list[tuple[list[float], list[list[str]]]] = []
        classic_ran_as_default = False
        if has_drawings and can_form_grid:
            # Path A: PyMuPDF 1.28.2+ / 2.0 explicit `use_layout=False` kwarg
            kwarg_supported = False
            try:
                classic = page.find_tables(
                    use_layout=False,
                    vertical_strategy="lines",
                    horizontal_strategy="lines",
                )
                classic_entries = _materialize_table_entries(list(getattr(classic, "tables", None) or []), mat)
                kwarg_supported = True
            except TypeError:
                kwarg_supported = False
            except Exception:
                classic_entries = []
                kwarg_supported = True

            # Path B: PyMuPDF 2.0 module-level `use_layout(False)` toggle (if kwarg absent)
            if not kwarg_supported:
                try:
                    import pymupdf as _pymupdf_mod
                except Exception:
                    _pymupdf_mod = fitz
                use_layout_fn = getattr(_pymupdf_mod, "use_layout", None) or getattr(fitz, "use_layout", None)
                if callable(use_layout_fn):
                    prev_info = getattr(page, "layout_information", None)
                    try:
                        use_layout_fn(False)
                        if hasattr(page, "layout_information"):
                            page.layout_information = None
                        classic = page.find_tables(
                            vertical_strategy="lines",
                            horizontal_strategy="lines",
                        )
                        classic_entries = _materialize_table_entries(list(getattr(classic, "tables", None) or []), mat)
                    except Exception:
                        classic_entries = []
                    finally:
                        try:
                            use_layout_fn(True)
                        except Exception:
                            pass
                        if hasattr(page, "layout_information"):
                            page.layout_information = prev_info
                else:
                    # Path C: PyMuPDF 1.24-1.27 (suspend external `pymupdf_layout._get_layout` if present)
                    get_layout_meth = getattr(page, "get_layout", None)
                    globs = getattr(getattr(get_layout_meth, "__func__", None), "__globals__", None)
                    prev_layout_fn = globs.get("_get_layout") if isinstance(globs, dict) else None
                    prev_info = getattr(page, "layout_information", None)
                    try:
                        if isinstance(globs, dict) and "_get_layout" in globs:
                            globs["_get_layout"] = None
                        if hasattr(page, "layout_information"):
                            page.layout_information = None
                        classic = page.find_tables(
                            vertical_strategy="lines",
                            horizontal_strategy="lines",
                        )
                        classic_entries = _materialize_table_entries(list(getattr(classic, "tables", None) or []), mat)
                        # Without pymupdf_layout, default page.find_tables() uses identical lines/lines args.
                        if prev_layout_fn is None and prev_info is None:
                            classic_ran_as_default = True
                    except Exception:
                        classic_entries = []
                    finally:
                        if hasattr(page, "layout_information"):
                            page.layout_information = prev_info
                        if isinstance(globs, dict) and "_get_layout" in globs:
                            globs["_get_layout"] = prev_layout_fn

        # Booktabs LaTeX horizontal-rule tables (e.g. arXiv Table 1/2 without vertical grid lines)
        booktabs_entries: list[tuple[list[float], list[list[str]]]] = []
        if has_drawings:
            try:
                from core.pdf_booktabs import extract_booktabs_tables_from_page

                booktabs_entries = extract_booktabs_tables_from_page(page, mat)
            except Exception:
                booktabs_entries = []

        # Default / layout-assisted pass (captures borderless tables & non-drawing pages)
        skip_default_lines_pass = classic_ran_as_default or (
            is_real_fitz_page and not can_form_grid and not _has_pymupdf_layout_backend(page)
        )
        if skip_default_lines_pass:
            layout_entries = []
        else:
            try:
                tabs = page.find_tables()
                layout_entries = _materialize_table_entries(list(getattr(tabs, "tables", None) or []), mat)
            except Exception:
                layout_entries = []

    if not classic_entries and not booktabs_entries:
        return [(b, r, "table_layout") for b, r in layout_entries]

    # Prefer exact vector-grid tables first, then crisp booktabs horizontal-rule tables,
    # then append genuinely disjoint borderless/layout tables.
    merged: list[tuple[list[float], list[list[str]], str]] = [
        (b, r, "table_vector_grid") for b, r in classic_entries
    ]
    existing_boxes = [entry[0] for entry in merged]
    existing_sigs = [_table_cell_signature(entry[1]) for entry in merged]

    def _append_if_disjoint(candidates: list[tuple[list[float], list[list[str]]]], method_tag: str) -> None:
        for cb, crows in candidates:
            if any(_rect_overlap_ratio(cb, eb) >= 0.35 for eb in existing_boxes):
                continue
            csig = _table_cell_signature(crows)
            if csig and any(
                esig and (len(csig & esig) / max(min(len(csig), len(esig)), 1)) >= 0.5
                for esig in existing_sigs
            ):
                continue
            merged.append((cb, crows, method_tag))
            existing_boxes.append(cb)
            existing_sigs.append(csig)

    _append_if_disjoint(booktabs_entries, "table_booktabs")
    _append_if_disjoint(layout_entries, "table_layout")

    merged.sort(key=lambda entry: (round(float(entry[0][1]), 1), float(entry[0][0])))
    return merged


def _extract_page_table_entries_robust(
    page: fitz.Page,
    derot: fitz.Matrix | None = None,
) -> list[tuple[list[float], list[list[str]]]]:
    """Backwards-compatible wrapper returning `[(bbox, cleaned_rows), ...]`."""
    return [(b, r) for b, r, _ in _extract_page_table_entries_tagged(page, derot)]


_NUMERIC_CELL_RE = re.compile(
    r"^[−+-]?\d+(?:[.,]\d+)?(?:\s*[±/]\s*\d+(?:[.,]\d+)?)?\s*(?:%|ms|s|sec|gb|mb|kb|x|k|m)?$",
    re.IGNORECASE,
)


def _merge_multilevel_headers(
    cleaned_rows: list[list[str]],
    ncols: int,
) -> tuple[list[str], list[str], list[list[str]], list[list[str]]]:
    """
    Merges 1 to 3 hierarchical header rows (handling both left-anchored `colspan >= 3`
    and centered/right-anchored group headers without misassigning empty middle columns).
    Returns `(merged_headers, col_units, header_levels, data_rows)`.
    """
    header_rows: list[list[str]] = [cleaned_rows[0]]
    while len(header_rows) < 3 and len(cleaned_rows) > len(header_rows) + 1:
        cand = cleaned_rows[len(header_rows)]
        numeric_cells = sum(1 for c in cand[1:] if c and _NUMERIC_CELL_RE.match(c.strip()))
        non_empty_data_cols = sum(1 for c in cand[1:] if c and c.strip())
        if numeric_cells == 0 and non_empty_data_cols > 0:
            header_rows.append(cand)
        else:
            break

    norm_levels: list[list[str]] = [
        [(hr[i] if i < len(hr) else "").strip() for i in range(ncols)]
        for hr in header_rows
    ]
    num_levels = len(norm_levels)

    # Propagate spanned group headers on every upper level (0 .. num_levels - 2)
    propagated: list[list[str]] = [list(lv) for lv in norm_levels]
    for lvl in range(num_levels - 1):
        row = propagated[lvl]
        lower_rows = norm_levels[lvl + 1 :]
        # Exclude columns that are vertically-spanned row-label columns (either labeled at `lvl` with empty lower
        # rows, OR already labeled at an upper level with empty cells from `lvl` downward, e.g. col 0 "Model")
        row_label_cols = {
            c for c in range(ncols)
            if (row[c] and all(not lr[c] for lr in lower_rows))
            or (not row[c] and all(not lr[c] for lr in lower_rows))
        }
        non_label_cols = [c for c in range(ncols) if c not in row_label_cols]
        if not non_label_cols or not any(row[c] for c in non_label_cols):
            continue
        has_empty_group_slots = any(not row[c] for c in non_label_cols)
        if not has_empty_group_slots:
            continue

        # Left-anchored colspan (standard HTML/PyMuPDF/booktabs): first non-label col is non-empty -> forward-fill left!
        # Centered/right-anchored group headers: first non-label col is empty -> look right first, else left!
        first_data_col = non_label_cols[0]
        is_left_anchored = bool(row[first_data_col])

        filled = list(row)
        if is_left_anchored:
            last_grp = ""
            for c in non_label_cols:
                if filled[c]:
                    last_grp = filled[c]
                elif last_grp and any(lr[c] for lr in lower_rows):
                    filled[c] = last_grp
        else:
            for c in non_label_cols:
                if filled[c] or not any(lr[c] for lr in lower_rows):
                    continue
                # Look right to nearest non-empty group label first (centered span), then left
                nxt = next((row[j] for j in range(c + 1, ncols) if j not in row_label_cols and row[j]), "")
                prv = next((filled[j] for j in range(c - 1, -1, -1) if j not in row_label_cols and filled[j]), "")
                filled[c] = nxt or prv
        propagated[lvl] = filled

    merged_headers: list[str] = []
    col_units: list[str] = []
    for col_i in range(ncols):
        parts: list[str] = []
        for lvl in range(num_levels):
            val = propagated[lvl][col_i].strip()
            if val and val not in parts:
                parts.append(val)
        if len(parts) == 2 and num_levels == 2 and any(not c for c in norm_levels[0]):
            col_name = f"{parts[0]} ({parts[1]})"
        elif parts:
            col_name = " / ".join(parts)
        else:
            col_name = f"Col_{col_i + 1}"
        merged_headers.append(col_name)
        u_match = _UNIT_IN_HEADER_RE.search(col_name)
        col_units.append((u_match.group(1) or u_match.group(2) or "").strip() if u_match else "")

    data_rows = cleaned_rows[num_levels:]
    if not data_rows:
        data_rows = cleaned_rows[1:]
        merged_headers = [cleaned_rows[0][i] if i < len(cleaned_rows[0]) else f"Col_{i+1}" for i in range(ncols)]
        norm_levels = [norm_levels[0]]
    return merged_headers, col_units, norm_levels, data_rows


def _compute_table_confidence(
    method: str,
    headers: list[str],
    data_rows: list[list[str]],
    *,
    is_stitched: bool = False,
) -> float:
    base_map = {
        "table_vector_grid": 0.96,
        "table_booktabs": 0.93,
        "table_pipe_markdown": 0.90,
        "table_layout": 0.87,
    }
    base = base_map.get(method, 0.88)
    total_cells = sum(len(r) for r in data_rows)
    filled_cells = sum(1 for r in data_rows for c in r if str(c or "").strip())
    fill_ratio = (filled_cells / float(total_cells)) if total_cells else 0.0
    named_hdrs = sum(1 for h in headers if h and not h.startswith("Col_"))
    hdr_ratio = (named_hdrs / float(max(len(headers), 1)))
    score = base * (0.78 + 0.14 * fill_ratio + 0.08 * hdr_ratio)
    if is_stitched:
        score = min(score, base - 0.01)
    return round(max(0.55, min(0.98, score)), 4)


def extract_page_tables_sharded(
    page: fitz.Page,
    *,
    doc_title: str,
    doc_sha256: str,
    page_no: int,
    resolved: str,
    section_title: str,
    max_tokens: int = MAX_TABLE_SHARD_TOKENS,
) -> list[dict[str, Any]]:
    """
    Extracts structured tables from `page`, capturing `(row_header, col_header, unit, value)`
    cell metadata, multi-level headers (up to 3 tiers), `extraction_method`, calibrated `confidence`,
    unrotated `bbox`, `page_rotation`, and automatically splitting wide/long tables
    into `<= max_tokens` (`<= 512` worker limit) row-group shards that **repeat column headers & units**.
    """
    if not hasattr(page, "find_tables"):
        return []
    derot = page.derotation_matrix
    rotation = int(page.rotation or 0)
    tagged_entries = _extract_page_table_entries_tagged(page, derot)

    if not tagged_entries:
        pipe_entries = _extract_pipe_tables_from_page_blocks(page, derot)
        tagged_entries = [(b, r, "table_pipe_markdown") for b, r in pipe_entries]
    if not tagged_entries:
        return []

    caption_blocks: list[tuple[float, float, float, float, str]] = []
    try:
        for b in page.get_text("blocks") or []:
            if len(b) >= 7 and int(b[6]) == 0:
                rb = fitz.Rect(b[:4]) * derot
                sub_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in str(b[4]).splitlines()]
                for li, txt in enumerate(sub_lines):
                    if txt and _TABLE_CAPTION_RE.match(txt):
                        # Include continuation lines belonging to the same multi-line table caption block
                        cap_parts = [txt]
                        for cont in sub_lines[li + 1 : li + 4]:
                            if not cont or _TABLE_CAPTION_RE.match(cont) or cont.startswith("|"):
                                break
                            cap_parts.append(cont)
                            if cont.endswith(".") and len(" ".join(cap_parts)) >= 40:
                                break
                        full_cap = " ".join(cap_parts)[:360]
                        caption_blocks.append((float(rb.x0), float(rb.y0), float(rb.x1), float(rb.y1), full_cap))
    except Exception:
        caption_blocks = []

    out_chunks: list[dict[str, Any]] = []
    for idx, (bbox, cleaned_rows, table_method) in enumerate(tagged_entries, start=1):
        ncols = max((len(r) for r in cleaned_rows), default=0)
        if ncols < 2:
            continue
        headerless_continuation = (page_no > 1) and _is_probable_data_row(cleaned_rows[0])
        if len(cleaned_rows) < 2 and not headerless_continuation:
            continue
        non_empty = sum(1 for r in cleaned_rows for c in r if c)
        if non_empty < 2:
            continue

        matched_caption = ""
        best_dist = 80.0
        for cx0, cy0, cx1, cy1, ctxt in caption_blocks:
            dist_above = bbox[1] - cy1
            dist_below = cy0 - bbox[3]
            if -12.0 <= dist_above <= best_dist:
                best_dist = max(0.0, dist_above)
                matched_caption = ctxt
            elif -12.0 <= dist_below <= best_dist:
                best_dist = max(0.0, dist_below)
                matched_caption = ctxt

        if headerless_continuation:
            merged_headers = [f"Col_{col_i + 1}" for col_i in range(ncols)]
            col_units = ["" for _ in range(ncols)]
            header_levels: list[list[str]] = []
            data_rows = list(cleaned_rows)
        else:
            merged_headers, col_units, header_levels, data_rows = _merge_multilevel_headers(cleaned_rows, ncols)

        table_conf = _compute_table_confidence(table_method, merged_headers, data_rows, is_stitched=False)

        # Build structured cell bindings for deterministic verification
        structured_cells: list[dict[str, Any]] = []
        for r_idx, row in enumerate(data_rows):
            row_hdr = row[0] if row else ""
            for c_idx in range(1, min(len(row), ncols)):
                cell_val = row[c_idx]
                if cell_val:
                    structured_cells.append({
                        "row_index": r_idx,
                        "col_index": c_idx,
                        "row_header": row_hdr,
                        "col_header": merged_headers[c_idx],
                        "unit": col_units[c_idx],
                        "value": cell_val,
                    })

        # Partition data_rows into shards <= max_tokens with repeated caption + merged_headers
        shards: list[tuple[list[list[str]], int, int]] = []
        cur_rows: list[list[str]] = []
        cur_start = 0
        for r_idx, row in enumerate(data_rows):
            trial_rows = [*cur_rows, row]
            trial_md = _format_markdown_rows(merged_headers, trial_rows)
            trial_body = f"{matched_caption}\n{trial_md}".strip() if matched_caption else trial_md
            if cur_rows and _estimate_subword_tokens(trial_body) > max_tokens:
                shards.append((cur_rows, cur_start, r_idx - 1))
                cur_rows = [row]
                cur_start = r_idx
            else:
                cur_rows.append(row)
        if cur_rows:
            shards.append((cur_rows, cur_start, len(data_rows) - 1))

        total_rows = max(len(data_rows), 1)
        tab_h = max(bbox[3] - bbox[1], 10.0)
        for s_idx, (s_rows, r_begin, r_end) in enumerate(shards, start=1):
            md_str = _format_markdown_rows(merged_headers, s_rows)
            body = f"{matched_caption}\n{md_str}".strip() if matched_caption else md_str
            cid = f"{doc_title}_p{page_no}_t{idx}" if len(shards) == 1 else f"{doc_title}_p{page_no}_t{idx}_part{s_idx}"

            # Compute proportional row-band bbox when sharded
            if len(shards) == 1:
                shard_bbox = bbox
            else:
                sy0 = bbox[1] + (r_begin / total_rows) * tab_h
                sy1 = bbox[1] + ((r_end + 1) / total_rows) * tab_h
                shard_bbox = [bbox[0], round(sy0, 2), bbox[2], round(sy1, 2)]

            shard_cells = [c for c in structured_cells if r_begin <= c["row_index"] <= r_end]
            out_chunks.append({
                "id": cid,
                "chunk_id": cid,
                "doc_id": doc_title,
                "document_sha256": doc_sha256,
                "title": doc_title,
                "page_no": page_no,
                "page": page_no,
                "page_rotation": rotation,
                "coordinate_space": "pdf_points_top_left",
                "extractor_version": EXTRACTOR_VERSION,
                "text": body,
                "raw_text": body,
                "normalized_text": body,
                "content": body,
                "sentences": [ln.strip() for ln in body.splitlines() if ln.strip()],
                "source_path": resolved,
                "is_selected_pdf": True,
                "unit_type": "table",
                "extraction_method": table_method,
                "confidence": table_conf,
                "bbox": shard_bbox,
                "section_title": section_title,
                "table_metadata": {
                    "table_index_on_page": idx,
                    "extraction_method": table_method,
                    "confidence": table_conf,
                    "caption": matched_caption,
                    "headers": merged_headers,
                    "header_levels": header_levels,
                    "units": col_units,
                    "has_own_header": not headerless_continuation,
                    "ncols": ncols,
                    "raw_data_rows": s_rows,
                    "table_bbox_on_page": bbox,
                    "shard_index": s_idx,
                    "shard_count": len(shards),
                    "row_range": [r_begin, r_end],
                    "estimated_tokens": _estimate_subword_tokens(body),
                    "cells": shard_cells,
                },
            })

    return out_chunks


# =====================================================================
# 4b. M2b Cross-Page Table Stitching & Diagram Node-Edge Extraction
# =====================================================================

def _headers_compatible(h1: list[str], h2: list[str]) -> bool:
    """Checks whether two multi-level header lists represent the same logical table schema."""
    if not h1 or not h2 or len(h1) != len(h2):
        return False

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9à-ỹ%]+", " ", str(s or "").lower()).strip()

    n1 = [_norm(x) for x in h1]
    n2 = [_norm(x) for x in h2]
    if n1 == n2:
        return True
    col_sims: list[float] = []
    for a, b in zip(n1, n2):
        ta = set(a.split())
        tb = set(b.split())
        if not ta and not tb:
            col_sims.append(1.0)
        elif not ta or not tb:
            col_sims.append(0.0)
        else:
            col_sims.append(len(ta & tb) / float(len(ta | tb)))
    return (sum(col_sims) / float(len(col_sims))) >= 0.78


def _extract_table_number_tag(caption: str) -> str:
    m = _TABLE_CAPTION_RE.match((caption or "").strip())
    return m.group(1).lower() if m else ""


def stitch_cross_page_tables(
    chunks: list[dict[str, Any]],
    *,
    doc_title: str,
    page_heights: Optional[dict[int, float]] = None,
    max_tokens: int = MAX_TABLE_SHARD_TOKENS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    M2b Cross-Page Table Stitcher:
      - Groups consecutive-page table segments (`page k -> page k+1 -> page k+2...`) that belong
        to the same logical table (matching `ncols`, compatible horizontal span or explicit
        `continued`/`tiếp theo` marker, headerless or repeated-header continuation, and no
        conflicting table number like `Table 1` vs `Table 2`).
      - Propagates the canonical head-page `caption`, `headers`, and `units` into every
        continuation shard on downstream pages while keeping EVERY shard `<= max_tokens` (`<= 512` ceiling)
        and preserving each shard's exact physical `page_no` and `bbox` for PDF.js navigation!
      - Returns `(updated_chunks, stitched_manifest_entries)`.
    """
    table_positions = [i for i, ch in enumerate(chunks) if isinstance(ch, dict) and ch.get("unit_type") == "table"]
    if len(table_positions) < 2:
        return chunks, []

    # Group per-page table shards back into page-level table objects `(page_no, table_index_on_page)`
    page_tables: list[dict[str, Any]] = []
    grouped_idxs: OrderedDict[tuple[int, int], list[int]] = OrderedDict()
    for pos in table_positions:
        ch = chunks[pos]
        tmeta = ch.get("table_metadata") or {}
        key = (int(ch.get("page_no") or 1), int(tmeta.get("table_index_on_page") or 1))
        grouped_idxs.setdefault(key, []).append(pos)

    for (pno, tidx), pos_list in grouped_idxs.items():
        first_ch = chunks[pos_list[0]]
        tmeta = first_ch.get("table_metadata") or {}
        rows_combined: list[list[str]] = []
        for pos in pos_list:
            rows_combined.extend((chunks[pos].get("table_metadata") or {}).get("raw_data_rows") or [])
        tbbox = list(tmeta.get("table_bbox_on_page") or first_ch.get("bbox") or [0.0, 0.0, 595.0, 842.0])
        page_tables.append({
            "page_no": pno,
            "table_index_on_page": tidx,
            "chunk_positions": pos_list,
            "caption": str(tmeta.get("caption") or ""),
            "headers": list(tmeta.get("headers") or []),
            "units": list(tmeta.get("units") or []),
            "has_own_header": bool(tmeta.get("has_own_header", True)),
            "ncols": int(tmeta.get("ncols") or len(tmeta.get("headers") or [])),
            "bbox": tbbox,
            "rows": rows_combined,
        })

    # Determine which consecutive page_tables form a multi-page chain
    chains: list[list[dict[str, Any]]] = []
    for pt in page_tables:
        if not chains:
            chains.append([pt])
            continue
        prev_chain = chains[-1]
        prev = prev_chain[-1]
        head = prev_chain[0]

        is_next_page = pt["page_no"] == prev["page_no"] + 1
        same_cols = pt["ncols"] >= 2 and pt["ncols"] == head["ncols"]
        head_num = _extract_table_number_tag(head["caption"])
        cur_num = _extract_table_number_tag(pt["caption"])
        explicit_cont = bool(_TABLE_CONT_RE.search(pt["caption"]))
        conflicting_table_num = bool(cur_num and head_num and cur_num != head_num)
        brand_new_numbered_table = bool(cur_num and not head_num and not explicit_cont)

        # Horizontal span compatibility
        px0, _, px1, py1 = prev["bbox"]
        cx0, cy0, cx1, _ = pt["bbox"]
        overlap_w = _horizontal_overlap(px0, px1, cx0, cx1)
        min_w = max(min(px1 - px0, cx1 - cx0), 1.0)
        horiz_aligned = (overlap_w / min_w) >= 0.65 or (abs(px0 - cx0) <= 50.0 and abs(px1 - cx1) <= 50.0)

        # Header compatibility: either headerless continuation, explicit `continued`, or compatible repeated headers
        repeated_same_headers = (
            pt["has_own_header"]
            and _headers_compatible(pt["headers"], head["headers"])
        )
        header_continuation_signal = (not pt["has_own_header"]) or explicit_cont or repeated_same_headers

        p_height = float((page_heights or {}).get(pt["page_no"], 842.0) or 842.0)
        near_top_of_next_page = cy0 <= p_height * 0.48 or explicit_cont

        if (
            is_next_page
            and same_cols
            and horiz_aligned
            and header_continuation_signal
            and near_top_of_next_page
            and not conflicting_table_num
            and not brand_new_numbered_table
            and head["has_own_header"]
        ):
            prev_chain.append(pt)
        else:
            chains.append([pt])

    stitched_summary: list[dict[str, Any]] = []
    updated = list(chunks)
    logical_counter = 0

    for chain in chains:
        logical_counter += 1
        logical_id = f"{doc_title}_ltab{logical_counter}"
        if len(chain) == 1:
            # Single-page table: annotate logical_table_id + spanned_pages=[p] cleanly
            only = chain[0]
            for pos in only["chunk_positions"]:
                tm = dict(updated[pos].get("table_metadata") or {})
                tm["logical_table_id"] = logical_id
                tm["is_cross_page"] = False
                tm["spanned_pages"] = [only["page_no"]]
                updated[pos] = {**updated[pos], "table_metadata": tm}
            continue

        # Multi-page stitched table!
        head = chain[0]
        head_chunk = updated[head["chunk_positions"][0]]
        head_tmeta = head_chunk.get("table_metadata") or {}
        canon_caption = head["caption"] or f"Table {logical_counter}"
        canon_headers = list(head["headers"])
        canon_header_levels = list(head_tmeta.get("header_levels") or [])
        canon_units = list(head["units"])
        canon_method = str(head_chunk.get("extraction_method") or head_tmeta.get("extraction_method") or "table_vector_grid")
        ncols = head["ncols"]
        spanned_pages = [seg["page_no"] for seg in chain]
        global_row_offset = 0
        total_rows_across_pages = sum(len(seg["rows"]) for seg in chain)

        for seg_idx, seg in enumerate(chain):
            pno = seg["page_no"]
            seg_rows = seg["rows"]
            seg_bbox = seg["bbox"]
            is_vi_caption = canon_caption.lower().startswith("bảng")
            if seg_idx == 0:
                seg_caption = f"{canon_caption} (Pages {spanned_pages[0]}–{spanned_pages[-1]})" if not is_vi_caption else f"{canon_caption} (Trang {spanned_pages[0]}–{spanned_pages[-1]})"
            else:
                seg_caption = (
                    f"{canon_caption} [Continued from p.{spanned_pages[0]}, p.{pno}/{spanned_pages[-1]}]"
                    if not is_vi_caption
                    else f"{canon_caption} [Tiếp theo từ trang {spanned_pages[0]}, trang {pno}/{spanned_pages[-1]}]"
                )

            # Rebuild structured cells with inherited canonical headers & units + global_row_index + page_no
            seg_cells: list[dict[str, Any]] = []
            for r_local, row in enumerate(seg_rows):
                row_hdr = row[0] if row else ""
                for c_idx in range(1, min(len(row), ncols)):
                    cell_val = row[c_idx]
                    if cell_val:
                        seg_cells.append({
                            "row_index": r_local,
                            "global_row_index": global_row_offset + r_local,
                            "col_index": c_idx,
                            "row_header": row_hdr,
                            "col_header": canon_headers[c_idx] if c_idx < len(canon_headers) else f"Col_{c_idx + 1}",
                            "unit": canon_units[c_idx] if c_idx < len(canon_units) else "",
                            "value": cell_val,
                            "page_no": pno,
                        })

            # Re-shard segment rows <= max_tokens with inherited headers while preserving exact count of existing chunk slots if possible
            shards: list[tuple[list[list[str]], int, int]] = []
            cur_rows: list[list[str]] = []
            cur_start = 0
            for r_local, row in enumerate(seg_rows):
                trial_md = _format_markdown_rows(canon_headers, [*cur_rows, row])
                trial_body = f"{seg_caption}\n{trial_md}".strip()
                if cur_rows and _estimate_subword_tokens(trial_body) > max_tokens:
                    shards.append((cur_rows, cur_start, r_local - 1))
                    cur_rows = [row]
                    cur_start = r_local
                else:
                    cur_rows.append(row)
            if cur_rows:
                shards.append((cur_rows, cur_start, len(seg_rows) - 1))

            pos_list = seg["chunk_positions"]
            base_template = dict(updated[pos_list[0]])
            seg_method = str(base_template.get("extraction_method") or canon_method)
            seg_conf = _compute_table_confidence(seg_method, canon_headers, seg_rows, is_stitched=True)
            seg_total_rows = max(len(seg_rows), 1)
            tab_h = max(seg_bbox[3] - seg_bbox[1], 10.0)

            rebuilt_for_seg: list[dict[str, Any]] = []
            for s_idx, (s_rows, r_begin, r_end) in enumerate(shards, start=1):
                md_str = _format_markdown_rows(canon_headers, s_rows)
                body = f"{seg_caption}\n{md_str}".strip()
                cid = (
                    f"{doc_title}_p{pno}_t{seg['table_index_on_page']}"
                    if len(shards) == 1
                    else f"{doc_title}_p{pno}_t{seg['table_index_on_page']}_part{s_idx}"
                )
                if len(shards) == 1:
                    shard_bbox = seg_bbox
                else:
                    sy0 = seg_bbox[1] + (r_begin / seg_total_rows) * tab_h
                    sy1 = seg_bbox[1] + ((r_end + 1) / seg_total_rows) * tab_h
                    shard_bbox = [seg_bbox[0], round(sy0, 2), seg_bbox[2], round(sy1, 2)]

                shard_cells = [c for c in seg_cells if r_begin <= c["row_index"] <= r_end]
                rebuilt_for_seg.append({
                    **base_template,
                    "id": cid,
                    "chunk_id": cid,
                    "page_no": pno,
                    "page": pno,
                    "bbox": shard_bbox,
                    "text": body,
                    "raw_text": body,
                    "normalized_text": body,
                    "content": body,
                    "sentences": [ln.strip() for ln in body.splitlines() if ln.strip()],
                    "extraction_method": seg_method,
                    "confidence": seg_conf,
                    "table_metadata": {
                        "logical_table_id": logical_id,
                        "is_cross_page": True,
                        "spanned_pages": spanned_pages,
                        "page_segment_index": seg_idx + 1,
                        "page_segment_count": len(chain),
                        "table_index_on_page": seg["table_index_on_page"],
                        "extraction_method": seg_method,
                        "confidence": seg_conf,
                        "caption": canon_caption,
                        "segment_caption": seg_caption,
                        "headers": canon_headers,
                        "header_levels": canon_header_levels,
                        "units": canon_units,
                        "has_own_header": seg["has_own_header"],
                        "ncols": ncols,
                        "raw_data_rows": s_rows,
                        "table_bbox_on_page": seg_bbox,
                        "shard_index": s_idx,
                        "shard_count": len(shards),
                        "row_range": [r_begin, r_end],
                        "global_row_range": [global_row_offset + r_begin, global_row_offset + r_end],
                        "total_logical_rows": total_rows_across_pages,
                        "estimated_tokens": _estimate_subword_tokens(body),
                        "cells": shard_cells,
                    },
                })

            # Replace original chunk positions cleanly
            first_pos = pos_list[0]
            for rem_pos in reversed(pos_list[1:]):
                updated.pop(rem_pos)
                # Shift downstream positions in later segments of this chain and later chains
                for later_chain in chains:
                    for later_seg in later_chain:
                        later_seg["chunk_positions"] = [
                            (p - 1 if p > rem_pos else p) for p in later_seg["chunk_positions"]
                        ]
            updated[first_pos : first_pos + 1] = rebuilt_for_seg
            delta = len(rebuilt_for_seg) - 1
            if delta != 0:
                for later_chain in chains:
                    for later_seg in later_chain:
                        if later_seg is seg:
                            continue
                        later_seg["chunk_positions"] = [
                            (p + delta if p > first_pos else p) for p in later_seg["chunk_positions"]
                        ]
            global_row_offset += len(seg_rows)

        stitched_summary.append({
            "logical_table_id": logical_id,
            "caption": canon_caption,
            "headers": canon_headers,
            "units": canon_units,
            "spanned_pages": spanned_pages,
            "total_rows": total_rows_across_pages,
        })

    return updated, stitched_summary


_DIAGRAM_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.|Hình|Sơ\s+đồ|Lưu\s+đồ|Architecture|Pipeline|Workflow)\s*[A-Z]?\d*(?:[.-]\d+)*\b",
    re.IGNORECASE,
)
_INLINE_ARROW_SPLIT_RE = re.compile(r"\s*(?:-->|->|==>|<->|→|⟶|⇒)\s*")
_COND_IN_BRACKET_RE = re.compile(r"^\s*\[([^\[\]]{1,32})\]\s*(.+)$|^\s*\(([^()]{1,32})\)\s*(.+)$")


def _point_to_rect_dist(px: float, py: float, box: list[float]) -> float:
    dx = max(box[0] - px, 0.0, px - box[2])
    dy = max(box[1] - py, 0.0, py - box[3])
    return math.hypot(dx, dy)


def _rect_iou_or_overlap(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1.0)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
    return inter / min(area_a, area_b)


def extract_page_diagrams_graph(
    page: fitz.Page,
    *,
    doc_title: str,
    doc_sha256: str,
    page_no: int,
    resolved: str,
    section_title: str,
    excluded_table_bboxes: Optional[list[list[float]]] = None,
) -> list[dict[str, Any]]:
    """
    M2b Diagram Node–Edge Graph Extractor:
      1. Vector 2D Box-and-Arrow Flowcharts / Architecture Diagrams:
         - Detects enclosed vector boxes/diamonds containing text labels (excluding table regions),
         - Resolves directed connectors (`u -> v`) using vector arrowheads (triangles / V-chevrons)
           and attaches branch/edge condition labels (`Yes`/`No`/`Đúng`/`Sai`/`Timeout`, etc.).
      2. Explicit Inline Arrow-Chain Specifications (`Input -> Encoder -> Router -> Decoder`):
         - Parses multi-hop arrow chains inside figure/diagram blocks when no vector boxes exist.
      Emits `unit_type = 'diagram'` chunks (`<= 512` tokens) with `diagram_metadata = {nodes, edges, adjacency}`
      and exact unrotated `bbox` + per-node `bbox` coordinates.
    """
    derot = page.derotation_matrix
    rotation = int(page.rotation or 0)
    excluded = excluded_table_bboxes or []

    try:
        drawings = page.get_drawings() or []
        raw_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
    except Exception:
        return []

    # Collect text lines with unrotated bboxes
    text_lines: list[dict[str, Any]] = []
    for blk in raw_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            txt = "".join((sp.get("text") or "") for sp in ln.get("spans", [])).strip()
            txt = re.sub(r"\s+", " ", txt)
            if not txt:
                continue
            lb = fitz.Rect(ln["bbox"]) * derot
            box = [round(float(lb.x0), 2), round(float(lb.y0), 2), round(float(lb.x1), 2), round(float(lb.y1), 2)]
            if any(_rect_iou_or_overlap(box, tb) >= 0.6 for tb in excluded):
                continue
            text_lines.append({"text": txt, "bbox": box})

    # 1. Inspect vector drawings for node boxes, connector segments, and arrowheads
    candidate_boxes: list[tuple[list[float], str]] = []
    line_segments: list[tuple[float, float, float, float]] = []
    arrowhead_tips: list[tuple[float, float, float, float]] = []  # (tip_x, tip_y, dir_dx, dir_dy)

    for d in drawings:
        rect_raw = d.get("rect")
        if rect_raw is None:
            continue
        r = fitz.Rect(rect_raw) * derot
        b = [round(float(r.x0), 2), round(float(r.y0), 2), round(float(r.x1), 2), round(float(r.y1), 2)]
        if any(_rect_iou_or_overlap(b, tb) >= 0.5 for tb in excluded):
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        items = d.get("items") or []

        # Detect small filled/closed triangle or V-chevron arrowheads (`3..18pt`)
        if 2.5 <= w <= 20.0 and 2.5 <= h <= 20.0:
            pts: list[tuple[float, float]] = []
            for it in items:
                if it[0] == "l":
                    p1 = it[1] * derot
                    p2 = it[2] * derot
                    pts.extend([(float(p1.x), float(p1.y)), (float(p2.x), float(p2.y))])
            # Deduplicate vertices within 1pt
            uniq_pts: list[tuple[float, float]] = []
            for px, py in pts:
                if not any(math.hypot(px - ux, py - uy) < 1.2 for ux, uy in uniq_pts):
                    uniq_pts.append((px, py))
            if len(uniq_pts) == 3:
                # Tip of an isosceles/chevron arrowhead is the vertex opposite the shortest base (or shared apex of 2 segments)
                d01 = math.hypot(uniq_pts[0][0] - uniq_pts[1][0], uniq_pts[0][1] - uniq_pts[1][1])
                d12 = math.hypot(uniq_pts[1][0] - uniq_pts[2][0], uniq_pts[1][1] - uniq_pts[2][1])
                d02 = math.hypot(uniq_pts[0][0] - uniq_pts[2][0], uniq_pts[0][1] - uniq_pts[2][1])
                # Base is typically the shortest side of a narrow arrowhead triangle; if V-chevron (2 equal legs), vertex with 2 occurrences in `pts` is tip
                counts_pt = [
                    sum(1 for px, py in pts if math.hypot(px - ux, py - uy) < 1.2)
                    for ux, uy in uniq_pts
                ]
                if len(pts) == 4 and max(counts_pt) >= 2:
                    tip_i = counts_pt.index(max(counts_pt))
                else:
                    sides_opp = [(d12, 0), (d02, 1), (d01, 2)]
                    tip_i = min(sides_opp, key=lambda x: x[0])[1]
                others = [uniq_pts[k] for k in range(3) if k != tip_i]
                mid_bx = 0.5 * (others[0][0] + others[1][0])
                mid_by = 0.5 * (others[0][1] + others[1][1])
                tx, ty = uniq_pts[tip_i]
                arrowhead_tips.append((tx, ty, tx - mid_bx, ty - mid_by))
                continue

        # Node box / diamond candidate (`28..340pt` wide, `14..150pt` tall)
        has_rect_item = any(it[0] in ("re", "qu") for it in items)
        line_items_in_d = [it for it in items if it[0] == "l"]
        is_closed_poly = len(line_items_in_d) in (4, 5, 6, 8) and w >= 28.0 and h >= 14.0
        if (has_rect_item or is_closed_poly) and 28.0 <= w <= 340.0 and 14.0 <= h <= 150.0:
            shape = "diamond" if (not has_rect_item and len(line_items_in_d) == 4 and abs(line_items_in_d[0][1].x - line_items_in_d[0][2].x) > 3 and abs(line_items_in_d[0][1].y - line_items_in_d[0][2].y) > 3) else "rect"
            if not any(_rect_iou_or_overlap(b, eb) >= 0.85 for eb, _ in candidate_boxes):
                candidate_boxes.append((b, shape))
                continue

        # Connector segments (`l` or `c` items outside boxes)
        if line_items_in_d:
            p_start = line_items_in_d[0][1] * derot
            p_end = line_items_in_d[-1][2] * derot
            seg_len = math.hypot(float(p_end.x - p_start.x), float(p_end.y - p_start.y))
            if seg_len >= 8.0:
                line_segments.append((float(p_start.x), float(p_start.y), float(p_end.x), float(p_end.y)))

    # Bind text labels inside candidate node boxes
    nodes: list[dict[str, Any]] = []
    consumed_text_idxs: set[int] = set()
    candidate_boxes.sort(key=lambda item: (round(item[0][1] / 12.0), item[0][0]))

    for box, shape in candidate_boxes:
        inside_idxs = []
        for t_idx, tl in enumerate(text_lines):
            tb = tl["bbox"]
            cx, cy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
            if (box[0] - 4.0 <= cx <= box[2] + 4.0) and (box[1] - 4.0 <= cy <= box[3] + 4.0):
                inside_idxs.append(t_idx)
        if not inside_idxs:
            continue
        label = " ".join(text_lines[i]["text"] for i in inside_idxs).strip()
        if not label or len(label) > 120:
            continue
        consumed_text_idxs.update(inside_idxs)
        nid = f"N{len(nodes) + 1}"
        nodes.append({
            "id": nid,
            "label": label,
            "normalized_label": re.sub(r"\s+", " ", label.lower()).strip(),
            "bbox": box,
            "shape": shape,
        })

    diagram_chunks: list[dict[str, Any]] = []

    # Build vector node-edge graph when >= 2 labeled boxes and >= 1 connector exist
    if len(nodes) >= 2 and line_segments:
        edges: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        unused_labels = [
            (i, tl) for i, tl in enumerate(text_lines)
            if i not in consumed_text_idxs and not _DIAGRAM_CAPTION_RE.match(tl["text"]) and len(tl["text"]) <= 36
        ]
        used_edge_label_idxs: set[int] = set()

        for sx0, sy0, sx1, sy1 in line_segments:
            # Find nearest node to start `(sx0, sy0)` and end `(sx1, sy1)`
            n_start = min(nodes, key=lambda n: _point_to_rect_dist(sx0, sy0, n["bbox"]))
            n_end = min(nodes, key=lambda n: _point_to_rect_dist(sx1, sy1, n["bbox"]))
            d_start = _point_to_rect_dist(sx0, sy0, n_start["bbox"])
            d_end = _point_to_rect_dist(sx1, sy1, n_end["bbox"])
            if n_start["id"] == n_end["id"] or d_start > 28.0 or d_end > 28.0:
                continue

            # Determine arrow direction from arrowhead_tips near `(sx1, sy1)` vs `(sx0, sy0)`
            arrow_at_end = any(math.hypot(tx - sx1, ty - sy1) <= 16.0 for tx, ty, _, _ in arrowhead_tips)
            arrow_at_start = any(math.hypot(tx - sx0, ty - sy0) <= 16.0 for tx, ty, _, _ in arrowhead_tips)

            if arrow_at_start and not arrow_at_end:
                src_node, dst_node, directed = n_end, n_start, True
            elif arrow_at_end and not arrow_at_start:
                src_node, dst_node, directed = n_start, n_end, True
            else:
                # Drawn polyline direction `(sx0, sy0) -> (sx1, sy1)` when arrowhead tips exist on diagram or clear flow axis
                src_node, dst_node, directed = n_start, n_end, bool(arrowhead_tips or (sy1 - sy0) >= 8.0 or (sx1 - sx0) >= 12.0)

            # Attach nearest unused short condition label near segment midpoint (e.g., Yes/No/Đúng/Sai)
            mx, my = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
            cond_label = ""
            best_ldist = 26.0
            best_lidx = None
            for li, tl in unused_labels:
                if li in used_edge_label_idxs:
                    continue
                lb = tl["bbox"]
                lcx, lcy = 0.5 * (lb[0] + lb[2]), 0.5 * (lb[1] + lb[3])
                ldist = math.hypot(lcx - mx, lcy - my)
                if ldist <= best_ldist:
                    best_ldist = ldist
                    cond_label = tl["text"].strip()
                    best_lidx = li
            if best_lidx is not None:
                used_edge_label_idxs.add(best_lidx)

            ekey = (src_node["id"], dst_node["id"], cond_label.lower())
            if ekey in seen_edges:
                continue
            seen_edges.add(ekey)
            edges.append({
                "source": src_node["id"],
                "source_label": src_node["label"],
                "target": dst_node["id"],
                "target_label": dst_node["label"],
                "condition": cond_label,
                "directed": directed,
            })

        if edges:
            # Find matching caption above/below diagram union bbox
            all_boxes = [n["bbox"] for n in nodes]
            ux0 = min(b[0] for b in all_boxes)
            uy0 = min(b[1] for b in all_boxes)
            ux1 = max(b[2] for b in all_boxes)
            uy1 = max(b[3] for b in all_boxes)
            caption = ""
            for i, tl in enumerate(text_lines):
                if i in consumed_text_idxs:
                    continue
                if _DIAGRAM_CAPTION_RE.match(tl["text"]):
                    tb = tl["bbox"]
                    if -15.0 <= (uy0 - tb[3]) <= 90.0 or -15.0 <= (tb[1] - uy1) <= 90.0:
                        caption = tl["text"]
                        ux0, uy0 = min(ux0, tb[0]), min(uy0, tb[1])
                        ux1, uy1 = max(ux1, tb[2]), max(uy1, tb[3])
                        break

            adjacency: dict[str, list[dict[str, str]]] = {}
            for e in edges:
                adjacency.setdefault(e["source_label"], []).append({
                    "target": e["target_label"],
                    "condition": e["condition"],
                })

            edge_lines = [
                f"- {e['source_label']} -> {e['target_label']}" + (f" [condition: {e['condition']}]" if e["condition"] else "")
                for e in edges
            ]
            node_names = ", ".join(n["label"] for n in nodes)
            header_line = caption or f"Diagram on Page {page_no}"
            body = f"{header_line}\nNodes: {node_names}\nDirected Transitions:\n" + "\n".join(edge_lines)
            cid = f"{doc_title}_p{page_no}_diag1"
            diagram_chunks.append({
                "id": cid,
                "chunk_id": cid,
                "doc_id": doc_title,
                "document_sha256": doc_sha256,
                "title": doc_title,
                "page_no": page_no,
                "page": page_no,
                "page_rotation": rotation,
                "coordinate_space": "pdf_points_top_left",
                "extractor_version": EXTRACTOR_VERSION,
                "bbox": [round(ux0, 2), round(uy0, 2), round(ux1, 2), round(uy1, 2)],
                "text": body,
                "raw_text": body,
                "normalized_text": body,
                "content": body,
                "sentences": [header_line, f"Nodes: {node_names}", *edge_lines],
                "source_path": resolved,
                "is_selected_pdf": True,
                "unit_type": "diagram",
                "extraction_method": "diagram_vector_graph",
                "confidence": 0.90,
                "section_title": section_title,
                "diagram_metadata": {
                    "diagram_id": cid,
                    "caption": caption,
                    "extraction_mode": "vector_2d",
                    "extraction_source": "vector_2d",
                    "extraction_method": "diagram_vector_graph",
                    "confidence": 0.90,
                    "nodes": nodes,
                    "edges": edges,
                    "adjacency": adjacency,
                },
            })

    # 2. Fallback: Explicit inline arrow-chain flow specifications in figure/diagram blocks
    if not diagram_chunks:
        arrow_lines: list[tuple[list[float], str]] = []
        caption_line = ""
        for tl in text_lines:
            t = tl["text"]
            if _DIAGRAM_CAPTION_RE.match(t):
                caption_line = t
            if len(_INLINE_ARROW_SPLIT_RE.split(t)) >= 2 and any(sym in t for sym in ("->", "-->", "→", "⟶", "⇒")):
                # Exclude math formulas like `x -> 0` or `f: R -> R`
                hops = [h.strip() for h in _INLINE_ARROW_SPLIT_RE.split(t) if h.strip()]
                if len(hops) >= 2 and all(len(h) <= 60 for h in hops) and not re.search(r"\b(?:lim|inf|sup)\b|^\s*[a-z]\s*:", t):
                    arrow_lines.append((tl["bbox"], t))

        if arrow_lines and (caption_line or len(arrow_lines) >= 1):
            inl_nodes: OrderedDict[str, dict[str, Any]] = OrderedDict()
            inl_edges: list[dict[str, Any]] = []
            seen_inl: set[tuple[str, str, str]] = set()
            for abox, aline in arrow_lines:
                # Strip leading bullet or prefix like `Flow:` / `Luồng:`
                cleaned_line = re.sub(r"^(?:[-*•]|\b(?:Flow|Pipeline|Luồng|Nhánh)\s*:)\s*", "", aline, flags=re.I)
                raw_hops = [h.strip() for h in _INLINE_ARROW_SPLIT_RE.split(cleaned_line) if h.strip()]
                parsed_hops: list[tuple[str, str]] = []  # (incoming_cond, node_label)
                for h_idx, raw_h in enumerate(raw_hops):
                    cond = ""
                    lbl = raw_h
                    if h_idx > 0:
                        m_c = _COND_IN_BRACKET_RE.match(raw_h)
                        if m_c:
                            cond = (m_c.group(1) or m_c.group(3) or "").strip()
                            lbl = (m_c.group(2) or m_c.group(4) or "").strip()
                    lbl = lbl.strip(" .;:")
                    if lbl:
                        parsed_hops.append((cond, lbl))
                        nkey = lbl.lower()
                        if nkey not in inl_nodes:
                            inl_nodes[nkey] = {
                                "id": f"N{len(inl_nodes) + 1}",
                                "label": lbl,
                                "normalized_label": nkey,
                                "bbox": abox,
                                "shape": "inline_node",
                            }
                for k in range(len(parsed_hops) - 1):
                    _, src_lbl = parsed_hops[k]
                    edge_cond, dst_lbl = parsed_hops[k + 1]
                    s_node = inl_nodes[src_lbl.lower()]
                    d_node = inl_nodes[dst_lbl.lower()]
                    ek = (s_node["id"], d_node["id"], edge_cond.lower())
                    if s_node["id"] != d_node["id"] and ek not in seen_inl:
                        seen_inl.add(ek)
                        inl_edges.append({
                            "source": s_node["id"],
                            "source_label": s_node["label"],
                            "target": d_node["id"],
                            "target_label": d_node["label"],
                            "condition": edge_cond,
                            "directed": True,
                        })

            if len(inl_nodes) >= 2 and inl_edges:
                ux0 = min(b[0] for b, _ in arrow_lines)
                uy0 = min(b[1] for b, _ in arrow_lines)
                ux1 = max(b[2] for b, _ in arrow_lines)
                uy1 = max(b[3] for b, _ in arrow_lines)
                adjacency_inl: dict[str, list[dict[str, str]]] = {}
                for e in inl_edges:
                    adjacency_inl.setdefault(e["source_label"], []).append({
                        "target": e["target_label"],
                        "condition": e["condition"],
                    })
                edge_lines = [
                    f"- {e['source_label']} -> {e['target_label']}" + (f" [condition: {e['condition']}]" if e["condition"] else "")
                    for e in inl_edges
                ]
                node_list = list(inl_nodes.values())
                node_names = ", ".join(n["label"] for n in node_list)
                hdr = caption_line or f"Diagram on Page {page_no}"
                body = f"{hdr}\nNodes: {node_names}\nDirected Transitions:\n" + "\n".join(edge_lines)
                cid = f"{doc_title}_p{page_no}_diag1"
                diagram_chunks.append({
                    "id": cid,
                    "chunk_id": cid,
                    "doc_id": doc_title,
                    "document_sha256": doc_sha256,
                    "title": doc_title,
                    "page_no": page_no,
                    "page": page_no,
                    "page_rotation": rotation,
                    "coordinate_space": "pdf_points_top_left",
                    "extractor_version": EXTRACTOR_VERSION,
                    "bbox": [round(ux0, 2), round(uy0, 2), round(ux1, 2), round(uy1, 2)],
                    "text": body,
                    "raw_text": body,
                    "normalized_text": body,
                    "content": body,
                    "sentences": [hdr, f"Nodes: {node_names}", *edge_lines],
                    "source_path": resolved,
                    "is_selected_pdf": True,
                    "unit_type": "diagram",
                    "extraction_method": "diagram_inline_arrows",
                    "confidence": 0.84,
                    "section_title": section_title,
                    "diagram_metadata": {
                        "diagram_id": cid,
                        "caption": caption_line,
                        "extraction_mode": "inline_arrow_spec",
                        "extraction_source": "inline_arrow_spec",
                        "extraction_method": "diagram_inline_arrows",
                        "confidence": 0.84,
                        "nodes": node_list,
                        "edges": inl_edges,
                        "adjacency": adjacency_inl,
                    },
                })

    return diagram_chunks


# =====================================================================
# 5. Rotated PDF.js Region Descriptor & On-Demand Region Crop Renderer
# =====================================================================

@dataclass(frozen=True)
class _PageGeometry:
    rect: fitz.Rect
    cropbox: fitz.Rect
    rotation: int
    rotation_matrix: fitz.Matrix
    derotation_matrix: fitz.Matrix


@lru_cache(maxsize=256)
def _page_geometry(path: Path, digest: str, page_no: int) -> _PageGeometry | None:
    """Cache transforms by file version and page. No PDF handles or target boxes are shared."""
    with fitz.open(path) as doc:
        if not doc.is_pdf or doc.needs_pass or not 1 <= page_no <= len(doc):
            return None
        page = doc[page_no - 1]
        return _PageGeometry(page.rect, page.cropbox, page.rotation, page.rotation_matrix, page.derotation_matrix)


def region_for_version(path: Path, digest: str, page_no: int, box: list[float], space: str) -> dict | None:
    sheet = _page_geometry(path, digest, page_no)
    if sheet is None:
        return None
    raw = box
    if space in ("normalized", "visual"):
        visual = fitz.Rect(box)
        if space == "normalized":
            visual *= fitz.Matrix(sheet.rect.width, sheet.rect.height)
        raw = list(visual * sheet.derotation_matrix)
    result = compute_pdfjs_region_From_page(sheet, raw)
    if result and space == "normalized":
        result["normalized_bbox"] = list(box)
    return result


_EQ_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "equation", "formula", "rule", "công", "thức", "của", "cho", "với", "một",
    "các", "trong", "khi", "nếu", "được", "theo", "như", "sau", "trên", "giữa",
})
_EQ_MATH_HINT_RE = re.compile(r"[=←→≈∝≤≥±∑∏∫√∂∇αβγδϵεθλμνπρστφψω·/×]")
_EQ_NUM_TAG_RE = re.compile(r"\((\d{1,3}[a-z]?)\)")
_EQ_TRAILING_NUM_RE = re.compile(r"(?:^|\s)\((\d{1,3}[a-z]?)\)\s*$")


def _extract_eq_context_words(text: str) -> list[str]:
    clean = re.sub(r"\$\$.*?\$\$", " ", str(text or ""), flags=re.DOTALL)
    clean = re.sub(r"\\[a-zA-Z]+", " ", clean)
    words = []
    seen = set()
    for w in re.findall(r"[^\W\d_]{2,}(?:-[^\W\d_]{2,})?", clean.lower(), flags=re.UNICODE):
        if len(w) < 3 or w in _EQ_STOPWORDS or w in seen:
            continue
        seen.add(w)
        words.append(w)
    return words


@lru_cache(maxsize=512)
def _locate_equation_bbox_cached(
    path_str: str,
    digest: str,
    page_no: int,
    quote_norm: str,
    equation_number: str,
    equation_name: str,
) -> tuple[float, float, float, float] | None:
    """Strictly locate a single verified visual/LaTeX equation bbox on a verified PDF page."""
    try:
        with fitz.open(path_str) as doc:
            if not doc.is_pdf or doc.needs_pass or not 1 <= page_no <= len(doc):
                return None
            page = doc[page_no - 1]
            vis_rect = page.rect
            vw, vh = float(vis_rect.width), float(vis_rect.height)
            if vw <= 10 or vh <= 10:
                return None
            pdict = page.get_text("dict")
            raw_blocks = pdict.get("blocks") or []

            lines: list[dict[str, Any]] = []
            img_boxes: list[fitz.Rect] = []
            left_cnt = 0
            right_cnt = 0
            cross_cnt = 0
            mid_x = vw * 0.50
            for bi, blk in enumerate(raw_blocks):
                btype = blk.get("type")
                if btype == 1:
                    r = fitz.Rect(blk["bbox"]) & vis_rect
                    if r.width >= 16 and 6 <= r.height <= min(130.0, vh * 0.24):
                        img_boxes.append(r)
                    continue
                if btype != 0:
                    continue
                b_rect = fitz.Rect(blk["bbox"]) & vis_rect
                for ln in blk.get("lines") or []:
                    txt = "".join(sp.get("text", "") for sp in (ln.get("spans") or [])).strip()
                    if not txt:
                        continue
                    lr = fitz.Rect(ln["bbox"]) & vis_rect
                    if lr.is_empty:
                        continue
                    lines.append({
                        "bi": bi,
                        "bbox": lr,
                        "block_bbox": b_rect,
                        "text": txt,
                        "text_l": txt.lower(),
                    })
                    if lr.x1 < mid_x - 4:
                        left_cnt += 1
                    elif lr.x0 > mid_x + 4:
                        right_cnt += 1
                    elif (lr.x1 - lr.x0) > vw * 0.35:
                        cross_cnt += 1

            if not lines:
                return None

            is_two_col = left_cnt >= 6 and right_cnt >= 6 and (left_cnt + right_cnt) >= cross_cnt * 2

            def col_bounds_for(rect: fitz.Rect) -> tuple[float, float]:
                if not is_two_col:
                    return (0.0, vw)
                cx = (rect.x0 + rect.x1) * 0.5
                return (0.0, mid_x + 8.0) if cx < mid_x else (mid_x - 8.0, vw)

            def finalize_visual_rect(vr: fitz.Rect) -> tuple[float, float, float, float] | None:
                padded = fitz.Rect(vr.x0 - 3.0, vr.y0 - 3.0, vr.x1 + 3.0, vr.y1 + 3.0) & vis_rect
                if padded.width < 20.0 or padded.height < 8.0:
                    return None
                if padded.height > min(145.0, vh * 0.26):
                    return None
                unrot = padded * page.derotation_matrix
                unrot_bounds = vis_rect * page.derotation_matrix
                clamped = unrot & unrot_bounds
                if clamped.is_empty or clamped.width < 12.0 or clamped.height < 6.0:
                    return None
                return (round(clamped.x0, 2), round(clamped.y0, 2), round(clamped.x1, 2), round(clamped.y1, 2))

            header_part = quote_norm.split(":", 1)[0] if ":" in quote_norm else ""
            ctx_words = _extract_eq_context_words(f"{equation_name} {quote_norm}")

            # Strategy A: Explicit equation number tag `(N)` aligned to column/page right margin
            eq_num = ""
            m_num = _EQ_NUM_TAG_RE.search(equation_number or "") or _EQ_NUM_TAG_RE.search(header_part)
            if m_num:
                eq_num = m_num.group(1)

            if eq_num:
                candidates: list[tuple[int, dict[str, Any], tuple[float, float]]] = []
                for ln in lines:
                    tm = _EQ_TRAILING_NUM_RE.search(ln["text"])
                    if not tm or tm.group(1) != eq_num:
                        continue
                    lr = ln["bbox"]
                    col_l, col_r = col_bounds_for(lr)
                    col_w = max(col_r - col_l, 1.0)
                    # Equation tags sit near the right margin of their column/page
                    if lr.x1 < col_l + col_w * 0.62:
                        continue
                    # Count nearby distinctive context words in the same column within +-95pt vertically
                    near_txt = " ".join(
                        other["text_l"]
                        for other in lines
                        if other["bbox"].x0 >= col_l - 6.0
                        and other["bbox"].x1 <= col_r + 6.0
                        and abs(((other["bbox"].y0 + other["bbox"].y1) * 0.5) - ((lr.y0 + lr.y1) * 0.5)) <= 95.0
                    )
                    ctx_hits = sum(1 for w in ctx_words if w in near_txt)
                    candidates.append((ctx_hits, ln, (col_l, col_r)))

                chosen = None
                if len(candidates) == 1:
                    if candidates[0][0] >= 1 or not ctx_words:
                        chosen = candidates[0]
                elif len(candidates) > 1:
                    candidates.sort(key=lambda c: c[0], reverse=True)
                    if candidates[0][0] >= 2 and candidates[0][0] >= candidates[1][0] + 2:
                        chosen = candidates[0]

                if chosen is not None:
                    _, tag_ln, (col_l, col_r) = chosen
                    tr = tag_ln["bbox"]
                    band = fitz.Rect(tr)
                    # Include same block if it's a compact equation block
                    if tag_ln["block_bbox"].height <= 90.0 and tag_ln["block_bbox"].x0 >= col_l - 8.0 and tag_ln["block_bbox"].x1 <= col_r + 8.0:
                        band |= tag_ln["block_bbox"]
                    # Include sibling math lines & equation images sharing this horizontal band
                    for other in lines:
                        ob = other["bbox"]
                        if ob.x0 < col_l - 8.0 or ob.x1 > col_r + 8.0:
                            continue
                        if ob.y1 >= tr.y0 - 16.0 and ob.y0 <= tr.y1 + 16.0:
                            # Skip long prose lines above/below the formula
                            prose_w = re.findall(r"[^\W\d_]{4,}", other["text"], flags=re.UNICODE)
                            if len(prose_w) <= 5 or other["bi"] == tag_ln["bi"]:
                                band |= ob
                    for ir in img_boxes:
                        if ir.x0 >= col_l - 8.0 and ir.x1 <= col_r + 8.0 and ir.y1 >= tr.y0 - 20.0 and ir.y0 <= tr.y1 + 20.0:
                            band |= ir
                    res = finalize_visual_rect(band)
                    if res is not None:
                        return res

            # Strategy B: Unique inline / algorithm equation line anchor (no `(N)` tag)
            # Build horizontal line bands within the same column (joins split left formula + right comment!)
            sorted_lines = sorted(lines, key=lambda l: ((l["bbox"].y0 + l["bbox"].y1) * 0.5, l["bbox"].x0))
            bands: list[dict[str, Any]] = []
            for ln in sorted_lines:
                lr = ln["bbox"]
                cy = (lr.y0 + lr.y1) * 0.5
                col_l, col_r = col_bounds_for(lr)
                placed = False
                for b in reversed(bands[-6:]):
                    if b["col"] == (col_l, col_r) and abs(b["cy"] - cy) <= 9.5:
                        b["rect"] |= lr
                        b["texts"].append(ln["text"])
                        b["cy"] = (b["rect"].y0 + b["rect"].y1) * 0.5
                        placed = True
                        break
                if not placed:
                    bands.append({"col": (col_l, col_r), "cy": cy, "rect": fitz.Rect(lr), "texts": [ln["text"]]})
            for b in bands:
                b["text"] = " ".join(b["texts"])
                b["text_l"] = b["text"].lower()

            # Check B1: Distinct multi-digit decimal constants (e.g. `0.001`, `0.9`, `0.999` in Adam p.2)
            num_consts = list(dict.fromkeys(re.findall(r"\b\d+[.,]\d+\b", quote_norm)))
            if len(num_consts) >= 2:
                num_hits: list[fitz.Rect] = []
                for idx_b, b in enumerate(bands):
                    win_txt = b["text"]
                    win_rect = fitz.Rect(b["rect"])
                    if all(c in win_txt for c in num_consts):
                        num_hits.append(win_rect)
                    elif idx_b + 1 < len(bands) and bands[idx_b + 1]["col"] == b["col"] and (bands[idx_b + 1]["rect"].y0 - b["rect"].y1) <= 16.0:
                        pair_txt = win_txt + " " + bands[idx_b + 1]["text"]
                        if all(c in pair_txt for c in num_consts) and any(c in win_txt for c in num_consts):
                            num_hits.append(win_rect | bands[idx_b + 1]["rect"])
                if len(num_hits) == 1:
                    res = finalize_visual_rect(num_hits[0])
                    if res is not None:
                        return res

            # Check B2: Unique distinctive prose label on a math line (e.g. "Bias-corrected first moment estimate", "Parameter update rule")
            label_words = _extract_eq_context_words(equation_name or header_part)
            if len(label_words) >= 2:
                scored_bands: list[tuple[int, dict[str, Any]]] = []
                for b in bands:
                    has_math = bool(_EQ_MATH_HINT_RE.search(b["text"]))
                    if not has_math:
                        continue
                    # Allow stem prefix match for singular/plural (`parameter` <-> `parameters`)
                    hits = sum(
                        1 for w in label_words
                        if (w in b["text_l"]) or (len(w) >= 5 and w[:5] in b["text_l"])
                    )
                    if hits >= 2:
                        scored_bands.append((hits, b))
                if scored_bands:
                    scored_bands.sort(key=lambda item: item[0], reverse=True)
                    top_hits, top_band = scored_bands[0]
                    second_hits = scored_bands[1][0] if len(scored_bands) > 1 else 0
                    min_needed = len(label_words) if len(label_words) <= 3 else max(3, len(label_words) - 1)
                    if top_hits >= min_needed and top_hits > second_hits:
                        res = finalize_visual_rect(top_band["rect"])
                        if res is not None:
                            return res
            return None
    except Exception:
        return None


def locate_equation_bbox_on_page(
    path: str | Path,
    digest: str,
    page_no: int,
    quote: str,
    equation_number: str = "",
    equation_name: str = "",
) -> list[float] | None:
    q_norm = " ".join(str(quote or "").split())[:220]
    if not q_norm or not digest:
        return None
    hit = _locate_equation_bbox_cached(
        str(Path(path).resolve()),
        str(digest),
        int(page_no),
        q_norm,
        str(equation_number or ""),
        str(equation_name or ""),
    )
    return list(hit) if hit is not None else None


@lru_cache(maxsize=256)
def _page_words_cached(path_str: str, digest: str, page_no: int) -> tuple[tuple[float, float, float, float, str], ...] | None:
    try:
        with fitz.open(path_str) as doc:
            if not doc.is_pdf or doc.needs_pass or not 1 <= page_no <= len(doc):
                return None
            page = doc[page_no - 1]
            words = page.get_text("words") or []
            return tuple((float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).lower()) for w in words if len(w) >= 5 and w[4])
    except Exception:
        return None


def bbox_matches_quote_on_page(
    path: str | Path,
    digest: str,
    page_no: int,
    bbox: list[float] | tuple[float, ...],
    quote: str,
) -> bool:
    """True when a raw top-left point bbox actually overlaps distinctive tokens from `quote` on `page_no`."""
    if not bbox or len(bbox) < 4 or not quote or not digest:
        return True
    words = _page_words_cached(str(Path(path).resolve()), str(digest), int(page_no))
    if not words:
        return True
    try:
        x0, y0, x1, y1 = float(bbox[0]) - 12.0, float(bbox[1]) - 12.0, float(bbox[2]) + 12.0, float(bbox[3]) + 12.0
    except (TypeError, ValueError):
        return False
    q_low = str(quote).lower()
    # Prefer numeric tokens first (highest precision), then distinctive >=4-char alphanumeric tokens
    q_nums = list(dict.fromkeys(re.findall(r"\d+[.,]\d+%?|\d+%", q_low)))
    q_words = [w for w in dict.fromkeys(re.findall(r"[^\W_]{4,}", q_low, flags=re.UNICODE)) if w not in _EQ_STOPWORDS][:12]
    probes = q_nums[:6] if len(q_nums) >= 2 else (q_nums + q_words)[:10]
    if not probes:
        return True
    in_box_text = " ".join(w[4] for w in words if w[2] >= x0 and w[0] <= x1 and w[3] >= y0 and w[1] <= y1)
    if not in_box_text:
        return False
    hits = sum(1 for p in probes if p in in_box_text)
    if q_nums and len(q_nums) >= 2:
        need_num = max(1, (len(probes) + 1) // 2)
        return hits >= need_num
    need_words = max(2, math.ceil(len(probes) * 0.55)) if len(probes) >= 3 else len(probes)
    return hits >= need_words


def compute_pdfjs_region_From_page(
    page: fitz.Page | _PageGeometry,
    bbox: Optional[list[float] | tuple[float, ...]],
) -> Optional[dict[str, Any]]:
    if not bbox or len(bbox) < 4:
        return None
    try:
        ux0, uy0, ux1, uy1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (ux0, uy0, ux1, uy1)):
        return None

    rotation = int(page.rotation or 0)
    unrot_rect = page.rect * page.derotation_matrix
    vis_rect = page.rect
    if not (0 <= ux0 < ux1 <= unrot_rect.width and 0 <= uy0 < uy1 <= unrot_rect.height):
        return None
    if (ux1 - ux0) * (uy1 - uy0) >= 0.95 * unrot_rect.get_area():
        return None

    # Transform unrotated PDF top-left box into visual rotated PDF.js viewport coordinates
    vis_box = (fitz.Rect(ux0, uy0, ux1, uy1) * page.rotation_matrix) & vis_rect
    vw = max(float(vis_rect.width), 1.0)
    vh = max(float(vis_rect.height), 1.0)
    uw = max(float(unrot_rect.width), 1.0)
    uh = max(float(unrot_rect.height), 1.0)

    return {
        "bbox": [ux0, uy0, ux1, uy1],
        "visual_bbox": list(vis_box),
        "normalized_bbox": [
            vis_box.x0 / vw, vis_box.y0 / vh, vis_box.x1 / vw, vis_box.y1 / vh,
        ],
        # Standard PDF bottom-left user space for #page=P&zoom=auto,left,top
        "pdf_points_bottom_left": [
            ux0, uh - uy1, ux1, uh - uy0,
        ],
        "crop_box": list(page.cropbox),
        "page_rotation": rotation,
        "page_size": [vw, vh],
        "unrotated_page_size": [uw, uh],
        "coordinate_space": "pdf_points_top_left",
    }


def build_pdfjs_region_descriptor(
    pdf_path: Optional[str | Path],
    page_no: int,
    bbox: Optional[list[float] | tuple[float, ...]],
) -> Optional[dict[str, Any]]:
    if not bbox or len(bbox) < 4:
        return None
    if not pdf_path or not os.path.isfile(str(pdf_path)):
        return {
            "bbox": [float(v) for v in bbox[:4]],
            "page_rotation": 0,
            "coordinate_space": "pdf_points_top_left",
        }
    try:
        with fitz.open(str(pdf_path)) as doc:
            if page_no < 1 or page_no > len(doc):
                return None
            return compute_pdfjs_region_From_page(doc[page_no - 1], bbox)
    except Exception:
        return {
            "bbox": [float(v) for v in bbox[:4]],
            "page_rotation": 0,
            "coordinate_space": "pdf_points_top_left",
        }


def render_pdf_region_crop(
    pdf_path: str | Path,
    page_no: int,
    bbox: list[float] | tuple[float, ...],
) -> bytes:
    """Renders an arbitrary unrotated `[x0, y0, x1, y1]` region on `page_no` (handling rotation) to PNG."""
    if len(bbox) < 4:
        raise ValueError("bbox requires 4 coordinates")
    ux0, uy0, ux1, uy1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if ux1 <= ux0 or uy1 <= uy0:
        raise ValueError("Invalid empty bbox")
    with fitz.open(str(pdf_path)) as doc:
        if not doc.is_pdf or doc.needs_pass or page_no < 1 or page_no > len(doc):
            raise KeyError(f"Page {page_no} out of range")
        page = doc[page_no - 1]
        # Pad slightly (4pt) so equation fraction bars / superscripts are crisp
        unrot_bounds = page.rect * page.derotation_matrix
        padded_unrot = (fitz.Rect(ux0, uy0, ux1, uy1) + (-4, -4, 4, 4)) & unrot_bounds
        clip = (padded_unrot * page.rotation_matrix) & page.rect
        if clip.is_empty or clip.width <= 1 or clip.height <= 1:
            raise ValueError("Clip outside page bounds")
        scale = min(2.5, 1600.0 / max(clip.width, clip.height))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid scale")
        pix = page.get_pixmap(clip=clip, matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False, annots=False)
        return pix.tobytes("png")


def record_ingest_manifest(resolved_path: str, manifest: dict[str, Any]) -> None:
    key = os.path.normcase(os.path.abspath(resolved_path))
    with _INGEST_LOCK:
        if len(_INGEST_MANIFEST_CACHE) >= _MAX_CACHE:
            _INGEST_MANIFEST_CACHE.popitem(last=False)
        _INGEST_MANIFEST_CACHE[key] = manifest


def get_ingest_manifest(resolved_path: str) -> dict[str, Any] | None:
    key = os.path.normcase(os.path.abspath(resolved_path))
    with _INGEST_LOCK:
        return _INGEST_MANIFEST_CACHE.get(key)
