"""Bind figures selected by the graph to the PDFs selected for this run."""

import os
import re
from urllib.parse import quote

from core.pdf_targets import pdf_target_fields

_FIGURE_ID = re.compile(r"fig-[0-9a-f]{24}-p([1-9]\d*)-f[1-9]\d*")


def _path_key(path):
    return os.path.normcase(os.path.realpath(path))


def _hydrate_figure_region(entry: dict, document: dict, file_versions: dict | None = None) -> None:
    fields = pdf_target_fields(entry, document, entry["page"], file_versions)
    if fields.get("figure_box"):
        entry.update(fields)


def pin_answer_figures(trace: list, documents: list, selected_paths: list) -> None:
    """Replace graph-local paths with catalog IDs before exposing or saving a trace."""
    events = [entry for entry in trace if entry.get("action") == "answer_figures"]
    if not events:
        return
    selected = {_path_key(path) for path in selected_paths if path}
    by_path = {}
    for doc in documents:
        path = doc.get("path")
        if path:
            key = _path_key(path)
            if key in selected:
                by_path.setdefault(key, []).append(doc)
    for event in events:
        pinned = []
        seen = set()
        for ref in event.get("figures") or []:
            if not isinstance(ref, dict) or not isinstance(ref.get("source_path"), str):
                continue
            match = _FIGURE_ID.fullmatch(str(ref.get("figure_id", "")))
            page = ref.get("page_no")
            if not match or type(page) is not int or str(page) != match[1]:
                continue
            matches = by_path.get(_path_key(ref["source_path"]), [])
            if len(matches) != 1:
                continue
            doc = matches[0]
            key = (doc["id"], ref["figure_id"])
            if key in seen:
                continue
            seen.add(key)
            entry = {
                "figure_id": ref["figure_id"], "document_id": doc["id"],
                "document_name": doc.get("name") or doc["id"], "page": page,
                "label": str(ref.get("label") or ""), "caption": str(ref.get("caption") or ""),
            }
            _hydrate_figure_region(entry, doc)
            pinned.append(entry)
        event["figures"] = pinned


def answer_figures(
    trace: list,
    documents_by_id: dict[str, dict] | None = None,
    file_versions: dict | None = None,
) -> list[dict]:
    for event in reversed(trace):
        if event.get("action") == "answer_figures":
            results = []
            local_versions = file_versions if file_versions is not None else {}
            for ref in event.get("figures") or []:
                if not (
                    isinstance(ref, dict)
                    and isinstance(ref.get("document_id"), str)
                    and _FIGURE_ID.fullmatch(str(ref.get("figure_id", "")))
                ):
                    continue
                item = {
                    **ref,
                    "image_url": f"/api/documents/{quote(ref['document_id'], safe='')}/figures/{ref['figure_id']}",
                }
                if not item.get("figure_box"):
                    # Historical traces can carry the caption's rectangle as the figure bbox.
                    item.pop("bbox", None)
                    item.pop("pdfjs_region", None)
                    try:
                        doc = documents_by_id.get(ref["document_id"]) if documents_by_id is not None else None
                        if doc is None:
                            from core import db
                            doc = db.get_document(ref["document_id"])
                        if doc and type(item.get("page")) is int:
                            _hydrate_figure_region(item, doc, local_versions)
                    except Exception:
                        pass
                if item.get("document_sha256"):
                    item["image_url"] += f"?sha256={item['document_sha256']}"
                results.append(item)
            return results
    return []
