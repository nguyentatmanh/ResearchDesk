"""PDF target metadata shared by task events, node snapshots and the citation API."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.document_identity import (
    Resolution,
    _is_unset_page,
    make_occurrence_id,
    physical_page,
    resolve_item_page,
    resolve_source,
    valid_bbox,
)


def compact_target_quote(raw_text: Any, max_chars: int) -> str:
    """Keep the event budget without cutting the final token used for exact PDF matching."""
    text = " ".join(str(raw_text or "").split())
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars + 1)
    return text[:cut] if cut > 0 else text[:max_chars]


def resolve_target_source(item: Mapping[str, Any], sources: list, fallback_doc: str | None = None) -> Resolution:
    """Apply the same catalogue constraints to task events and aggregated node snapshots."""
    hint = dict(item)
    if catalog := item.get("catalog_id"):
        if item.get("document_id") and item["document_id"] != catalog:
            return Resolution("conflict")
        hint["document_id"] = catalog
    if fallback_doc and not any(hint.get(k) for k in ("document_id", "doc_id", "source_path", "path")):
        hint["doc_id"] = fallback_doc
    return resolve_source(hint, sources)


def _source_box(item: Mapping[str, Any], page: int) -> tuple[list[float] | None, str]:
    region = item.get("pdfjs_region")
    if not isinstance(region, Mapping) or physical_page(region.get("page", page)) != page:
        region = {}
    box = valid_bbox(item.get("bbox")) or valid_bbox(region.get("bbox"))
    if box:
        space = item.get("coordinate_space") or region.get("coordinate_space")
        if not space:
            space = "normalized" if max(box) <= 1 else "pdf_points_top_left"
        if space in ("pdf_points_top_left", "normalized", "visual"):
            return box, space
        return None, ""
    normalized = valid_bbox(item.get("normalized_bbox")) or valid_bbox(region.get("normalized_bbox"))
    if normalized:
        return normalized, "normalized"
    return valid_bbox(item.get("visual_bbox")) or valid_bbox(region.get("visual_bbox")), "visual"


def region_hints(item: Mapping[str, Any], page: int) -> list[dict[str, Any]]:
    """Preserve legacy search constraints without accepting a producer's own verification flag."""
    hints = []
    if not isinstance(item.get("regions"), list):
        return hints
    for raw in item["regions"]:
        if not isinstance(raw, Mapping):
            continue
        raw_has_page = not _is_unset_page(raw.get("page_no")) or not _is_unset_page(raw.get("page"))
        raw_page = resolve_item_page(raw) if raw_has_page else page
        if raw_page != page:
            continue
        if any(raw.get(key) and raw[key] != item.get(key) for key in ("occurrence_id", "document_sha256")):
            continue
        box, space = _source_box(raw, page)
        if box:
            key = {"normalized": "normalized_bbox", "visual": "visual_bbox"}.get(space, "bbox")
            hints.append({"page": page, key: box})
    return hints


def is_equation_target(item: Mapping[str, Any]) -> bool:
    """True when an evidence/source unit represents a Vision/LaTeX equation."""
    unit_type = str(item.get("unit_type") or "").strip().lower()
    if unit_type in ("equation", "formula"):
        return True
    for key in ("source_unit_id", "unit_id", "id", "chunk_id"):
        if str(item.get(key) or "").strip().startswith("vis_eq_"):
            return True
    method = str(item.get("extraction_method") or "").strip().lower()
    if "equation" in method:
        return True
    quote = str(item.get("quote") or item.get("text") or "")
    return "$$" in quote


def pdf_target_fields(
    item: Mapping[str, Any], document: Mapping[str, Any] | None, page: int,
    file_versions: dict[Path, str] | None = None,
) -> dict[str, Any]:
    """Use only a selected document's path. Unresolved geometry can never authorize a region fallback."""
    document = document or {}
    digest = document.get("sha256") or document.get("document_sha256") or item.get("document_sha256")
    meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
    figure_id = str(item.get("figure_id") or meta.get("figure_id") or "")
    figure = bool(figure_id) or item.get("unit_type") in ("figure", "chart", "diagram")
    equation = not figure and is_equation_target(item)
    text_only = item.get("extraction_method") in ("figure_caption", "figure_reference") or (
        meta.get("figure_field") in ("caption", "reference")
    )
    box, space = _source_box(item, page)
    orig_box, orig_space = box, space
    fields: dict[str, Any] = {"document_sha256": digest, "bbox": None}
    if equation:
        fields["unit_type"] = "equation"
        fields["extraction_method"] = str(item.get("extraction_method") or "vision")
    if hints := region_hints(item, page):
        fields["regions"] = hints
    if figure_id:
        fields["figure_id"] = figure_id
    if box:
        height = box[3] - box[1]
        if space == "normalized":
            if max(box) > 1 or height > (0.78 if figure else 0.36):
                box = None
        elif height > (620 if figure else 300):
            box = None
    # For an identified graphic figure, never expose an untrusted caption/chunk bbox before verification.
    graphic_with_id = bool(figure_id and figure and not text_only)
    if box and not graphic_with_id:
        fields["bbox"] = box
        if space == "normalized":
            fields["normalized_bbox"] = box
        elif space == "visual":
            fields["visual_bbox"] = box

    def _finalize_occurrence_id(
        resolved_digest: str | None, resolved_box: list[float] | None, resolved_space: str,
    ) -> str:
        # Derive identity from the full source before a live event truncates its display quote.
        explicit = str(item.get("occurrence_id") or "").strip()
        if explicit:
            return explicit
        return make_occurrence_id({
            **item,
            "document_id": document.get("id") or item.get("document_id"),
            "document_sha256": resolved_digest,
            "page_no": page,
            "bbox": resolved_box,
            "region_id": item.get("region_id") or figure_id or hints or None,
            "coordinate_space": resolved_space,
        })

    path = document.get("path")
    if path:
        try:
            source = Path(path).resolve()
            if source.suffix.lower() == ".pdf" and source.is_file():
                from core.pdf_ingest import compute_file_sha256, locate_equation_bbox_on_page, region_for_version

                # Hash once per emitted batch. A later replacement can preserve size and mtime.
                if file_versions is None:
                    file_versions = {}
                if source not in file_versions:
                    file_versions[source] = compute_file_sha256(source)
                actual = file_versions[source]
                if digest and actual != digest:
                    return {
                        "document_sha256": digest,
                        "bbox": None,
                        "occurrence_id": _finalize_occurrence_id(digest, orig_box, orig_space),
                    }
                digest = actual
                fields["document_sha256"] = actual
                if equation and not box:
                    eq_quote = str(item.get("quote") or item.get("text") or "")
                    eq_box = locate_equation_bbox_on_page(
                        source,
                        actual,
                        page,
                        eq_quote,
                        equation_number=str(meta.get("equation_number") or ""),
                        equation_name=str(meta.get("equation_name") or ""),
                    )
                    if eq_box:
                        box = eq_box
                        space = "pdf_points_top_left"
                        fields["bbox"] = box
                        fields["unit_type"] = "equation"
                        fields["extraction_method"] = str(item.get("extraction_method") or "vision")
                if box or figure_id:
                    if figure and not text_only:
                        from core.pdf_figures import indexed_figure_box

                        # A caption or a generic chunk bbox does not identify an image.
                        fig_box = indexed_figure_box(source, actual, page, figure_id)
                        if fig_box:
                            box = fig_box
                            space = "pdf_points_top_left"
                            fields["bbox"] = box
                            fields.pop("normalized_bbox", None)
                            fields.pop("visual_bbox", None)
                        else:
                            if graphic_with_id:
                                box = None
                                space = ""
                            fields["occurrence_id"] = _finalize_occurrence_id(digest, box, space)
                            return fields
                    if box:
                        desc = region_for_version(source, actual, page, box, space)
                        if desc:
                            fields.pop("regions", None)
                            fields.update(
                                bbox=box,
                                pdfjs_region=desc,
                                normalized_bbox=desc["normalized_bbox"],
                                visual_bbox=desc["visual_bbox"],
                                region_verified=True,
                            )
                            if figure and not text_only:
                                fields["figure_box"] = desc
        except (OSError, ValueError, RuntimeError, ImportError):
            # The source may be offline, encrypted or replaced after a run was saved.
            pass
    final_box = None if graphic_with_id and not fields.get("figure_box") else (box if box is not None else orig_box)
    final_space = "" if final_box is None else (space if box is not None else orig_space)
    fields["occurrence_id"] = _finalize_occurrence_id(digest, final_box, final_space)
    return fields
