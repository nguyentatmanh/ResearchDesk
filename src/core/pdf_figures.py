"""Locate figures in selected PDFs and render their original page regions on demand."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re
import threading

import fitz

_FIGURE_INDEX_LOCK = threading.RLock()


_CAPTION = re.compile(
    r"^\s*(?P<label>(?:fig(?:ure)?\.?|hình(?:\s+vẽ)?|biểu\s+đồ|sơ\s+đồ)"
    r"\s*(?:[A-Z]?\d+(?:[.-]\d+)*[a-z]?|[IVX]+))(?=\s|[:.()\-–—]|$)", re.I,
)
_CAPTION_BODY_PROSE_RE = re.compile(
    r"^\s*(?:fig(?:ure)?\.?|hình(?:\s+vẽ)?|biểu\s+đồ|sơ\s+đồ)"
    r"\s*(?:[A-Z]?\d+(?:[.-]\d+)*[a-z]?|[IVX]+)(?:\s*\([a-z0-9]+\))?"
    r"\s+(?:shows?|presents?|illustrates?|depicts?|demonstrates?|compares?|displays?|"
    r"summarizes?|indicates?|implies?|reports?|lists?|provides?|describes?|contains?|"
    r"reveals?|highlights?|confirms?|explains?|is|are|was|were|can|also)\b",
    re.I,
)
_FIGURE_ID = re.compile(r"fig-[0-9a-f]{24}-p([1-9]\d*)-f[1-9]\d*")


_PDF_LIGATURE_MAP = str.maketrans({
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "þ": "+",
})


def _clean_pdf_caption_text(text: str) -> str:
    """Normalize common PDF Symbol-font/ligature artifacts (e.g. Oxford `þ` -> `+`)."""
    cleaned = (text or "").translate(_PDF_LIGATURE_MAP)
    cleaned = re.sub(r"\(\s*\+\s*", "(+ ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _text_blocks(page):
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    groups = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        lines = []
        for line in block.get("lines", []):
            text = _clean_pdf_caption_text("".join(span["text"] for span in line["spans"]))
            if not text:
                continue
            box = fitz.Rect(line["bbox"])
            # MuPDF can place both captions of a two-column page in one text block.
            if lines and (_CAPTION.match(text) or box.x0 > bounds.x1 or box.x1 < bounds.x0):
                groups.append((bounds, " ".join(lines)))
                lines = []
            bounds = bounds | box if lines else box
            lines.append(text)
        if lines:
            groups.append((bounds, " ".join(lines)))
    return groups


def _vector_regions(page, bounds):
    # Paths inside a PDF form can extend well outside its visible clip (e.g. cropped slides).
    clips = {}
    boxes = []
    for path in page.get_cdrawings(extended=True):
        level = path["level"]
        while clips and next(reversed(clips)) >= level:
            clips.popitem()
        visible = next(reversed(clips.values())) if clips else bounds
        if path["type"] == "clip":
            clips[level] = visible & fitz.Rect(path["scissor"])
        elif path["type"] in {"s", "f", "fs"}:
            box = fitz.Rect(path["rect"]) + (-0.5, -0.5, 0.5, 0.5)
            box &= visible
            # Full-page backgrounds and page frames are layout, not figure regions.
            if box and box.get_area() < 0.85 * bounds.get_area():
                boxes.append(box)

    # Dense scatterplots may contain thousands of tiny paths. Coalesce nearby marks in
    # the same tile before clustering so the cost depends mainly on page dimensions.
    if len(boxes) > 800:
        tiles = {}
        for box in boxes:
            cell = (int(box.x0 // 12), int(box.y0 // 12))
            tiles[cell] = tiles[cell] | box if cell in tiles else box
        boxes = list(tiles.values())

    clusters = []
    for box in sorted(boxes, key=lambda r: (r.y0, r.x0)):
        touching = []
        vicinity = box + (-7, -7, 7, 7)
        for i, region in enumerate(clusters):
            if region.intersects(vicinity):
                touching.append(i)
        for i in reversed(touching):
            box |= clusters.pop(i)
        clusters.append(box)
    return [box for box in clusters if box.width >= 28 and box.height >= 20]


def _closest_caption(box, captions):
    best = None
    for index, (location, _, _) in enumerate(captions):
        overlap = max(0, min(box.x1, location.x1) - max(box.x0, location.x0))
        if overlap < 0.25 * min(box.width, location.width):
            continue
        below = location.y0 - box.y1
        above = box.y0 - location.y1
        if -3 <= below <= 65:
            # Scholarly figure captions sit below their figure; in vertically stacked figures,
            # never let the previous figure's bottom caption (sitting <2pt above this box) steal this figure.
            key = (0, max(0.0, below))
        elif -3 <= above <= 65:
            key = (1, max(0.0, above))
        elif 65 < below <= 78:
            key = (2, below)
        else:
            continue
        if best is None or key < best[0]:
            best = key, index
    return best[1] if best is not None else None


def _longest_true_run(arr1d) -> int:
    import numpy as np
    if not arr1d.any():
        return 0
    padded = np.concatenate(([False], arr1d, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int((ends - starts).max()) if len(starts) else 0


def _detect_scanned_diagram_boxes(page, bounds: fitz.Rect) -> list[fitz.Rect]:
    """Locate clean geometric diagram sub-regions on a scanned page (2-column & multi-figure aware)."""
    try:
        import numpy as np

        pix = page.get_pixmap(dpi=72, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n >= 3:
            rgb = arr[:, :, :3].astype(np.int16)
            colored = (np.max(rgb, axis=2) - np.min(rgb, axis=2)) > 18
            dark = np.min(rgb, axis=2) < 200
            mask = colored if int(colored.sum()) > 150 else dark
        else:
            mask = arr[:, :, 0] < 200

        mx, my = max(4, int(pix.width * 0.04)), max(4, int(pix.height * 0.04))
        mask[:my, :] = False
        mask[-my:, :] = False
        mask[:, :mx] = False
        mask[:, -mx:] = False

        gx0, gx1 = int(pix.width * 0.45), int(pix.width * 0.55)
        col_sums = mask.sum(axis=0)
        mid_x = gx0 + int(np.argmin(col_sums[gx0:gx1])) if gx1 > gx0 else pix.width // 2
        col_ranges = (
            [(mx, mid_x), (mid_x, pix.width - mx)]
            if int(col_sums[mid_x]) <= 12
            else [(mx, pix.width - mx)]
        )

        sx = bounds.width / float(pix.width)
        sy = bounds.height / float(pix.height)
        rects: list[fitz.Rect] = []
        pad = 6.0

        for cx0, cx1 in col_ranges:
            sub = mask[:, cx0:cx1]
            row_runs = np.array([_longest_true_run(sub[y, :]) for y in range(pix.height)])
            row_has_ink = sub.sum(axis=1) >= 2
            bridged = row_has_ink.copy()
            last_true = -1
            for y in range(len(row_has_ink)):
                if row_has_ink[y]:
                    if last_true != -1 and 0 < (y - last_true) <= 8:
                        bridged[last_true : y + 1] = True
                    last_true = y

            y = 0
            while y < len(bridged):
                if bridged[y]:
                    y0 = y
                    while y < len(bridged) and bridged[y]:
                        y += 1
                    y1 = y
                    if (y1 - y0) >= 28:
                        band_sub = sub[y0:y1, :]
                        col_runs = np.array([_longest_true_run(band_sub[:, x]) for x in range(band_sub.shape[1])])
                        tall_xs = np.where(col_runs >= 22)[0]
                        geom_mask = row_runs[y0:y1] >= 18
                        if len(tall_xs) > 0:
                            geom_mask = geom_mask | band_sub[:, tall_xs].any(axis=1)
                        geom_rows = np.where(geom_mask)[0]
                        max_h = int(row_runs[y0:y1].max()) if y1 > y0 else 0
                        max_v = int(col_runs.max()) if len(col_runs) else 0
                        if len(geom_rows) >= 1 and (max_h >= 40 or max_v >= 28):
                            gy0 = max(y0, y0 + int(geom_rows[0]) - 10)
                            gy1 = min(y1, y0 + int(geom_rows[-1]) + 12)
                            if gy0 >= int(pix.height * 0.88) and max_v < 24:
                                continue
                            if 28 <= (gy1 - gy0) <= int(pix.height * 0.72):
                                cols = np.where(sub[gy0:gy1, :].any(axis=0))[0]
                                if len(cols) > 0:
                                    x0, x1 = cx0 + int(cols[0]), cx0 + int(cols[-1]) + 1
                                    w = x1 - x0
                                    if w >= 50 and (w * (gy1 - gy0)) < 0.72 * pix.width * pix.height:
                                        rect = fitz.Rect(
                                            bounds.x0 + max(0.0, x0 * sx - pad),
                                            bounds.y0 + max(0.0, gy0 * sy - pad),
                                            bounds.x0 + min(bounds.width, x1 * sx + pad),
                                            bounds.y0 + min(bounds.height, gy1 * sy + 14.0),
                                        )
                                        if rect.get_area() > 0:
                                            rects.append(rect)
                else:
                    y += 1
        return rects[:4]
    except Exception:
        return []


def _detect_scanned_diagram_box(page, bounds: fitz.Rect) -> fitz.Rect | None:
    boxes = _detect_scanned_diagram_boxes(page, bounds)
    return boxes[0] if boxes else None


def _page_figures(page, *, doc_sha256: str = "", page_no: int = 0):
    bounds = page.rect * page.derotation_matrix
    blocks = _text_blocks(page)
    if blocks:
        from core.pdf_ingest import is_garbled_native_pdf_text, ocr_pdf_page_if_needed

        sample_txt = " ".join(txt for _, txt in blocks)
        if is_garbled_native_pdf_text(sample_txt):
            ocr_res = ocr_pdf_page_if_needed(page, doc_sha256=doc_sha256, page_no=page_no or (page.number + 1))
            ocr_blocks = []
            for ln in (ocr_res.get("lines") or []):
                t = _clean_pdf_caption_text(str(ln.get("text") or ""))
                b = ln.get("bbox")
                if t and isinstance(b, (list, tuple)) and len(b) == 4:
                    r = fitz.Rect(b) & bounds
                    if not r.is_empty:
                        ocr_blocks.append((r, t))
            if ocr_blocks:
                blocks = ocr_blocks
    captions = [
        (rect, text, match["label"])
        for rect, text in blocks
        if (match := _CAPTION.match(text)) and not _CAPTION_BODY_PROSE_RE.match(text)
    ]
    regions = []
    full_images = []
    for image in page.get_image_info():
        box = fitz.Rect(image["bbox"]) & bounds
        if box.get_area() >= 0.85 * bounds.get_area():
            full_images.append(box)
        elif box.width >= 28 and box.height >= 20 and box.get_area() >= 1000:
            regions.append((box, "image"))

    for box in _vector_regions(page, bounds):
        if not any((box & image_box).get_area() >= 0.90 * box.get_area() for image_box, _ in regions):
            regions.append((box, "vector"))

    # Several panel images may share a single caption. Render their union, including the labels.
    groups = {}
    for i, (box, kind) in enumerate(regions):
        caption_index = _closest_caption(box, captions)
        key = ("caption", caption_index) if caption_index is not None else ("region", i)
        if key in groups:
            groups[key][0] |= box
            if kind == "image":
                groups[key][1] = kind
        else:
            groups[key] = [box, kind]

    # Merge ungrouped horizontal sibling panels (e.g., wide two-column multi-panel figures whose
    # caption is aligned under only one half) into their caption group, while refusing to bridge
    # across a multi-line body-text column between the two regions.
    if captions and groups:
        prose_blocks = [
            rect for rect, txt in blocks
            if not _CAPTION.match(txt) and len(txt) >= 120 and rect.height >= 24
        ]
        changed = True
        while changed:
            changed = False
            caption_keys = [k for k in list(groups.keys()) if k[0] == "caption"]
            region_keys = [k for k in list(groups.keys()) if k[0] == "region"]
            for rkey in region_keys:
                if rkey not in groups:
                    continue
                rbox, rkind = groups[rkey]
                best_ckey = None
                best_gap = None
                for ckey in caption_keys:
                    cbox = groups[ckey][0]
                    if rbox.intersects(cbox):
                        best_ckey = ckey
                        best_gap = 0.0
                        break
                    v_overlap = max(0.0, min(cbox.y1, rbox.y1) - max(cbox.y0, rbox.y0))
                    min_h = max(1.0, min(cbox.height, rbox.height))
                    if v_overlap < 0.45 * min_h:
                        continue
                    h_gap = max(0.0, max(cbox.x0 - rbox.x1, rbox.x0 - cbox.x1))
                    if h_gap > 48.0:
                        continue
                    gap_x0 = min(cbox.x1, rbox.x1)
                    gap_x1 = max(cbox.x0, rbox.x0)
                    band_y0 = max(cbox.y0, rbox.y0)
                    band_y1 = min(cbox.y1, rbox.y1)
                    gap_rect = fitz.Rect(gap_x0, band_y0, gap_x1, band_y1)
                    if any(pb.intersects(gap_rect) for pb in prose_blocks):
                        continue
                    if best_gap is None or h_gap < best_gap:
                        best_gap = h_gap
                        best_ckey = ckey
                if best_ckey is not None:
                    groups[best_ckey][0] |= rbox
                    if rkind == "image":
                        groups[best_ckey][1] = "image"
                    del groups[rkey]
                    changed = True

    if not groups and full_images:
        # Crop clean intra-page geometric diagrams on standard unrotated full-page scans
        # (preserve full-page pixels on small/rotated scan pages to respect rotation/bounds contracts).
        cropped_list = (
            _detect_scanned_diagram_boxes(page, bounds)
            if (int(getattr(page, "rotation", 0) or 0) == 0 and bounds.width >= 350 and bounds.height >= 450)
            else []
        )
        if cropped_list:
            for idx, box in enumerate(cropped_list):
                groups[("scan", idx)] = [box, "scan"]
        else:
            groups[("scan", 0)] = [max(full_images, key=lambda box: box.get_area()), "scan"]

    figures = []
    for (group_type, index), (box, kind) in groups.items():
        label = caption = ""
        caption_bbox = None
        if group_type == "caption":
            caption_rect, caption, label = captions[index]
            caption_bbox = tuple(round(v, 2) for v in caption_rect)
        # Include searchable axis labels/titles adjacent to the drawing, while excluding
        # captions and paragraphs outside the drawing. The PNG keeps raster labels verbatim.
        nearby = (box + (-28, -16, 28, 16)) & bounds
        text = []
        for rect, line in blocks:
            if _CAPTION.match(line):
                continue
            if rect in box or (rect in nearby and len(line) <= 110):
                text.append(line)
                box |= rect
        box = (box + (-2, -2, 2, 2)) & bounds
        figures.append({
            "bbox": tuple(round(v, 2) for v in box), "kind": kind, "label": label,
            "caption": caption[:1800], "caption_bbox": caption_bbox, "embedded_text": "\n".join(text)[:3500],
        })
    return sorted(figures, key=lambda row: (row["bbox"][1], row["bbox"][0]))


def _file_version(path: Path) -> str:
    with path.open("rb") as pdf:
        return hashlib.file_digest(pdf, "sha256").hexdigest()


@lru_cache(maxsize=12)
def _figure_index(path: Path, version: str):
    with path.open("rb") as source:
        content_hash = hashlib.sha256()
        for chunk in iter(lambda: source.read(1 << 20), b""):
            content_hash.update(chunk)
        full_hex = content_hash.hexdigest()
        digest = full_hex[:24]
    from core.tools import _resolve_stable_doc_identity

    doc_id, _ = _resolve_stable_doc_identity(str(path), full_hex)
    figures = {}
    with fitz.open(path) as doc:
        if not doc.is_pdf or doc.needs_pass:
            raise ValueError("The file must be an accessible PDF.")
        for page_no, page in enumerate(doc, 1):
            for ordinal, item in enumerate(_page_figures(page, doc_sha256=full_hex, page_no=page_no), 1):
                figure_id = f"fig-{digest}-p{page_no}-f{ordinal}"
                figures[figure_id] = {
                    **item, "figure_id": figure_id, "page_no": page_no,
                    "doc_id": doc_id, "source_path": str(path),
                }
    if _file_version(path) != version:
        raise ValueError("PDF changed while its figures were being indexed.")
    return figures


def extract_pdf_figures(pdf_path: str | Path) -> list[dict]:
    """Return descriptors with one-based pages and unrotated PDF point coordinates."""
    path = Path(pdf_path).resolve()
    with _FIGURE_INDEX_LOCK:
        indexed = _figure_index(path, _file_version(path))
    return [
        {**item, "bbox": list(item["bbox"])}
        for item in indexed.values()
    ]


@lru_cache(maxsize=256)
def _page_figure_index(path: Path, version: str, page_no: int) -> dict[str, dict]:
    """Index figures for a single requested page instead of scanning the entire PDF."""
    digest = version[:24]
    figures: dict[str, dict] = {}
    with fitz.open(path) as doc:
        if not doc.is_pdf or doc.needs_pass:
            raise ValueError("The file must be an accessible PDF.")
        if page_no < 1 or page_no > len(doc):
            return figures
        page = doc[page_no - 1]
        for ordinal, item in enumerate(_page_figures(page, doc_sha256=version, page_no=page_no), 1):
            figure_id = f"fig-{digest}-p{page_no}-f{ordinal}"
            figures[figure_id] = {
                **item, "figure_id": figure_id, "page_no": page_no, "source_path": str(path),
            }
    if _file_version(path) != version:
        raise ValueError("PDF changed while its figures were being indexed.")
    return figures


def indexed_figure_box(path: Path, version: str, page: int, figure_id: str) -> list[float] | None:
    """Resolve the graphic by file version, page and ordinal, independently of caption coordinates."""
    if not _FIGURE_ID.fullmatch(figure_id) or not figure_id.startswith(f"fig-{version[:24]}-p{page}-"):
        return None
    with _FIGURE_INDEX_LOCK:
        figure = _page_figure_index(path, version, page).get(figure_id)
    return list(figure["bbox"]) if figure and figure["page_no"] == page else None


def figure_reference(figure: dict, query_terms: set[str]) -> dict | None:
    """Find an author's sentence that explicitly refers to this figure, with its own page and box."""
    label = _CAPTION.match(figure["label"])
    if not label:
        return None
    number = re.search(r"(?:[A-Z]?\d+(?:[.-]\d+)*[a-z]?|[IVX]+)$", label["label"], re.I)
    if not number:
        return None
    mention = re.compile(r"\b(?:fig(?:ure)?\.?|hình|biểu đồ|sơ đồ)\s*" + re.escape(number[0]) + r"(?![\w.-]\d|\w)", re.I)
    candidates = []
    from core.pdf_ingest import compute_file_sha256, is_garbled_native_pdf_text, ocr_pdf_page_if_needed

    doc_sha = ""
    try:
        doc_sha = compute_file_sha256(figure["source_path"])
    except OSError:
        doc_sha = ""
    with fitz.open(figure["source_path"]) as doc:
        origin = figure["page_no"] - 1
        for page_index in range(max(0, origin - 2), min(len(doc), origin + 3)):
            pg = doc[page_index]
            raw_blocks = list(pg.get_text("blocks") or [])
            page_sample = " ".join(_clean_pdf_caption_text(str(b[4])) for b in raw_blocks if len(b) >= 5)
            text_entries: list[tuple[str, list[float]]] = []
            if page_sample and is_garbled_native_pdf_text(page_sample):
                ocr_res = ocr_pdf_page_if_needed(pg, doc_sha256=doc_sha, page_no=page_index + 1)
                ocr_txt = _clean_pdf_caption_text(str(ocr_res.get("text") or ""))
                ocr_box = list(ocr_res.get("bbox") or list(pg.rect * pg.derotation_matrix))
                if ocr_txt:
                    text_entries.append((ocr_txt, ocr_box))
            else:
                for block in raw_blocks:
                    text_entries.append((_clean_pdf_caption_text(block[4]), list(block[:4])))
            for text, blk_box in text_entries:
                if not mention.search(text) or (figure["caption"] and text.startswith(figure["caption"])):
                    continue
                # Keep an initial 'Fig.' abbreviation attached to its number.
                for sentence in re.split(r"(?<!Fig\.)(?<!fig\.)(?<=[.!?])\s+(?=[A-ZÀ-Ỹ])", text):
                    if not 28 <= len(sentence) <= 700 or not mention.search(sentence):
                        continue
                    words = set(re.findall(r"\w+", sentence.casefold()))
                    score = (len(words & query_terms), -abs(page_index - origin))
                    candidates.append((score, {"text": sentence, "page_no": page_index + 1, "bbox": blk_box}))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def render_pdf_figure(pdf_path: str | Path, figure_id: str) -> bytes:
    """Render the catalogued region (including vector marks, overlays and image masks)."""
    match = _FIGURE_ID.fullmatch(figure_id) if isinstance(figure_id, str) else None
    if not match:
        raise KeyError(figure_id)
    path = Path(pdf_path).resolve()
    version = _file_version(path)
    page_no = int(match[1])
    with _FIGURE_INDEX_LOCK:
        item = _page_figure_index(path, version, page_no)[figure_id]
    with fitz.open(path) as doc:
        page = doc[item["page_no"] - 1]
        clip = fitz.Rect(item["bbox"]) * page.rotation_matrix
        # Keep large scans/posters bounded while retaining fine labels at up to 144 dpi.
        scale = min(2.0, 1800 / max(clip.width, clip.height))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid figure bounds.")
        image = page.get_pixmap(clip=clip, matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False, annots=False)
        png = image.tobytes("png")
    if _file_version(path) != version:
        raise KeyError(figure_id)
    return png
