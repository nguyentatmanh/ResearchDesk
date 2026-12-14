"""
Column-Aware Document & PDF Layout Parser.
Extracts verbatim SourceUnits with character offsets, bounding boxes, and SHA-256 provenance hashes.
Features:
  - Multi-column reading order sorting (prevents horizontal interleaving on 2-column papers).
  - Multi-format support: PDF, TXT, Markdown.
  - Safe fallback when PyMuPDF is not installed.
"""

from __future__ import annotations

import os
from typing import Any
from core.state import SourceUnit
from utils.logger import logger
import re

def is_boilerplate(text: str) -> bool:
    t = text.lower().strip()
    if "quyền riêng tư" in t and ("cookie" in t or "chúng tôi sử dụng" in t):
        return True
    if t in ["từ chối", "đồng ý tất cả", "từ chối\nđồng ý tất cả", "từ chối đồng ý tất cả"]:
        return True
    if t.startswith("http://") or t.startswith("https://"):
        return True
    if re.fullmatch(r"\d+/\d+", t):
        return True
    if re.fullmatch(r"\d{1,2}:\d{2}\s+\d{1,2}/\d{1,2}/\d{2,4}", t):
        return True
    return False



def sort_blocks_column_aware(blocks: list[tuple], page_width: float) -> list[tuple]:
    """
    Sorts PyMuPDF blocks according to standard scientific band-aware 2-column reading order:
    headers -> band_1(left col top-to-bottom, right col top-to-bottom) -> mid-page spanning block ->
    band_2(left col, right col) -> ... -> footers.
    """
    if not blocks:
        return []

    x_mid = page_width / 2.0
    left_blocks = []
    right_blocks = []
    full_span_blocks = []

    for b in blocks:
        # b: (x0, y0, x1, y1, text, block_no, block_type)
        x0, y0, x1, y1 = b[0], b[1], b[2], b[3]
        text = b[4].strip() if len(b) > 4 else ""
        if not text:
            continue

        width = x1 - x0
        # Treat wide blocks spanning across center as full-span (titles, abstracts, mid-page tables/figures)
        if width > (page_width * 0.62) or (x0 < x_mid * 0.85 and x1 > x_mid * 1.15):
            full_span_blocks.append(b)
        elif x1 <= (x_mid + 25):
            left_blocks.append(b)
        elif x0 >= (x_mid - 25):
            right_blocks.append(b)
        else:
            if x0 < x_mid:
                left_blocks.append(b)
            else:
                right_blocks.append(b)

    left_blocks.sort(key=lambda b: (b[1], b[0]))
    right_blocks.sort(key=lambda b: (b[1], b[0]))
    full_span_blocks.sort(key=lambda b: (b[1], b[0]))

    if left_blocks and right_blocks:
        min_col_y = min(left_blocks[0][1], right_blocks[0][1])
        max_col_y = max(left_blocks[-1][3], right_blocks[-1][3])
        headers = [b for b in full_span_blocks if b[3] <= min_col_y + 12.0]
        footers = [b for b in full_span_blocks if b[1] >= max_col_y - 12.0]
        mid_spans = [b for b in full_span_blocks if b not in headers and b not in footers]
        if not mid_spans:
            return headers + left_blocks + right_blocks + footers

        ordered = list(headers)
        prev_y = -1e9
        for span_b in mid_spans:
            sy0, sy1 = span_b[1], span_b[3]
            band_left = [lb for lb in left_blocks if prev_y <= lb[1] < sy0]
            band_right = [rb for rb in right_blocks if prev_y <= rb[1] < sy0]
            ordered.extend(band_left + band_right)
            ordered.append(span_b)
            prev_y = sy1
        ordered.extend([lb for lb in left_blocks if lb[1] >= prev_y])
        ordered.extend([rb for rb in right_blocks if rb[1] >= prev_y])
        ordered.extend(footers)
        return ordered

    # Single column layout: sort purely by Y
    all_blocks = [b for b in blocks if len(b) > 4 and b[4].strip()]
    all_blocks.sort(key=lambda b: (b[1], b[0]))
    return all_blocks


def parse_pdf_document(file_path: str) -> tuple[dict[str, Any], list[SourceUnit]]:
    """
    Parses a document (PDF, TXT, MD) into:
      1. document_schema (Structured sections, headers, tables)
      2. source_units (Normalized text blocks with offsets & provenance hashes)
    """
    if not os.path.exists(file_path):
        logger.warning(f"Document path not found: {file_path}")
        return {"error": "File not found", "sections": []}, []

    source_units: list[SourceUnit] = []
    sections: list[dict[str, Any]] = []
    doc_id = os.path.splitext(os.path.basename(file_path))[0]
    ext = os.path.splitext(file_path)[1].lower()

    # 1. Plain Text / Markdown Handler
    if ext in [".txt", ".md"]:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
            curr_offset = 0
            for i, p in enumerate(paragraphs):
                unit_id = f"{doc_id}_p1_b{i}"
                unit = SourceUnit(
                    id=unit_id,
                    text=p,
                    doc_id=doc_id,
                    page_no=1,
                    character_offset=curr_offset,
                    source_path=file_path,
                    extraction_method="plain_text",
                    confidence=1.0,
                )
                source_units.append(unit)
                curr_offset += len(p) + 2
                sections.append({"unit_id": unit_id, "category": "paragraph", "page_no": 1})
            return {"doc_id": doc_id, "total_units": len(source_units), "sections": sections}, source_units
        except Exception as e:
            logger.error(f"Failed to read text file {file_path}: {e}")

    # 2. PDF Handler with Column-Aware Sorting & Heuristic Guardrails
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(file_path)
        try:
            curr_offset = 0
            pages_meta = []

            for page_idx in range(len(doc)):
                page_no = page_idx + 1
                page = doc[page_idx]
                raw_blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, block_type)
                page_text = page.get_text("text").strip()
                has_text_layer = len(page_text) > 20
                images = page.get_images(full=True)
                page_area = max(page.rect.width * page.rect.height, 1.0)

                image_area_ratio = 0.0
                for img in images:
                    try:
                        img_bbox = page.get_image_bbox(img)
                        image_area_ratio += (img_bbox.width * img_bbox.height) / page_area
                    except Exception:
                        continue
                image_area_ratio = round(min(image_area_ratio, 1.0), 3)

                is_simple = len(raw_blocks) <= 15 and image_area_ratio < 0.1
                layout_type = "simple" if is_simple else ("complex" if has_text_layer else "scanned_image")

                # Detect whether page has a genuine 2-column layout
                page_w = float(page.rect.width or 1.0)
                mid_x = page_w * 0.5
                left_cnt = sum(1 for b in raw_blocks if len(b) > 4 and str(b[4]).strip() and (b[2] - b[0]) <= page_w * 0.62 and b[2] <= mid_x + 25)
                right_cnt = sum(1 for b in raw_blocks if len(b) > 4 and str(b[4]).strip() and (b[2] - b[0]) <= page_w * 0.62 and b[0] >= mid_x - 25)
                is_two_col = left_cnt >= 2 and right_cnt >= 2

                pages_meta.append({
                    "page_no": page_no,
                    "has_text_layer": has_text_layer,
                    "block_count": len(raw_blocks),
                    "image_area_ratio": image_area_ratio,
                    "layout_type": layout_type,
                    "is_two_column": is_two_col,
                })

                if not has_text_layer:
                    logger.warning(f"Page {page_no} has no digital text layer (scanned image detected). Flagging for OCR fallback.")

                # Apply Column-Aware Sorting
                sorted_blocks = sort_blocks_column_aware(raw_blocks, page.rect.width)

                for b in sorted_blocks:
                    text = b[4].strip()
                    if not text or is_boilerplate(text):
                        continue

                    bbox = [round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2)]
                    unit_id = f"{doc_id}_p{page_no}_b{len(source_units)}"

                    unit = SourceUnit(
                        id=unit_id,
                        text=text,
                        doc_id=doc_id,
                        page_no=page_no,
                        bbox=bbox,
                        character_offset=curr_offset,
                        source_path=file_path,
                        extraction_method="native_text_2col" if is_two_col else "native_text",
                        confidence=0.96 if is_two_col else 0.98,
                    )
                    source_units.append(unit)
                    curr_offset += len(text) + 1

                    category = "paragraph"
                    if len(text) < 100 and (text.isupper() or text.endswith(":")):
                        category = "section_header"
                    elif "\t" in text or "|" in text or "  " in text:
                        category = "table"

                    sections.append({
                        "unit_id": unit_id,
                        "category": category,
                        "page_no": page_no,
                        "bbox": bbox,
                        "text_preview": text[:80],
                    })

            total_pages = len(doc)
            logger.info(f"PyMuPDF parsed {len(source_units)} units across {total_pages} pages with column sorting.")
        finally:
            doc.close()

    except (ImportError, Exception) as fitz_err:
        if not isinstance(fitz_err, ImportError):
            logger.warning(f"PyMuPDF failed to parse {file_path} ({fitz_err}). Falling back to raw text parser.")
        logger.warning("PyMuPDF (fitz) is not installed. Using raw text fallback parser.")
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:
            content = "Binary PDF content unable to decode with plain text fallback."

        unit = SourceUnit(
            id=f"{doc_id}_p1_b0",
            text=content[:2500],
            doc_id=doc_id,
            page_no=1,
            character_offset=0,
            source_path=file_path,
            extraction_method="raw_text_fallback",
            confidence=0.5,
        )
        source_units.append(unit)
        sections.append({"unit_id": unit.id, "category": "paragraph", "page_no": 1, "bbox": None})

    document_schema = {
        "doc_id": os.path.basename(file_path),
        "total_units": len(source_units),
        "pages": pages_meta if "pages_meta" in locals() else [],
        "sections": sections,
    }

    return document_schema, source_units
