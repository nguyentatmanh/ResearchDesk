"""Resolve only within the selected documents. Content equality does not imply location equality."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import posixpath
from pathlib import PurePosixPath
import re
from typing import Any, Iterable, Mapping


def physical_page(value: Any) -> int | None:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,9}", value.strip()):
        value = int(value)
    return value if type(value) is int and value > 0 else None


def _is_unset_page(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def resolve_item_page(item: Mapping[str, Any], meta: Mapping[str, Any] | None = None) -> int | None:
    """Resolve physical page from `page_no` / `page` without dropping None placeholders or hiding conflicts."""
    raw_page_no = item.get("page_no")
    raw_page = item.get("page")
    has_page_no = not _is_unset_page(raw_page_no)
    has_page = not _is_unset_page(raw_page)
    if has_page_no or has_page:
        parsed_no = physical_page(raw_page_no) if has_page_no else None
        parsed_page = physical_page(raw_page) if has_page else None
        if (has_page_no and parsed_no is None) or (has_page and parsed_page is None):
            return None
        if parsed_no is not None and parsed_page is not None and parsed_no != parsed_page:
            return None
        return parsed_no if parsed_no is not None else parsed_page
    if isinstance(meta, Mapping):
        return resolve_item_page(meta)
    return None


def canonical_path(path: str) -> str:
    value = str(path or "").strip().replace("\\", "/")
    if not value:
        return ""
    value = posixpath.normpath(value)
    return value.casefold() if re.match(r"^(?:[a-zA-Z]:/|//)", value) else value


def _aliases(value: str) -> set[str]:
    name = PurePosixPath(canonical_path(value)).name.casefold()
    stem = name.removesuffix(".pdf")
    return {s for s in (name, stem) if s}


@dataclass(frozen=True)
class Resolution:
    status: str
    document: Mapping[str, Any] | None = None

    @property
    def document_id(self) -> str | None:
        return str(self.document["id"]) if self.document and self.document.get("id") else None


def resolve_document(
    sources: Iterable[Mapping[str, Any]], *, document_id: str = "", sha256: str = "",
    path: str = "", alias: str = "",
) -> Resolution:
    rows = list(sources)
    candidates = set(range(len(rows)))
    constraints = []
    if document_id:
        constraints.append({i for i, row in enumerate(rows) if str(row.get("id")) == str(document_id)})
    if path:
        constraints.append({i for i, row in enumerate(rows) if canonical_path(row.get("path")) == canonical_path(path)})
    if sha256:
        constraints.append({i for i, row in enumerate(rows)
                            if str(row.get("sha256") or row.get("document_sha256") or "").lower() == sha256.lower()})
    for matches in constraints:
        candidates &= matches
    if not constraints:
        aliases = _aliases(alias)
        candidates = {i for i, row in enumerate(rows)
                      if aliases & (_aliases(row.get("name")) | _aliases(row.get("path")) | _aliases(row.get("id")))}
    if not candidates:
        return Resolution("conflict" if len(constraints) > 1 and any(constraints) else "unresolved")
    if len(candidates) != 1:
        return Resolution("ambiguous")
    return Resolution("resolved", rows[next(iter(candidates))])


def resolve_source(item: Mapping[str, Any], sources: Iterable[Mapping[str, Any]]) -> Resolution:
    rows = list(sources)
    path = str(item.get("source_path") or item.get("path") or "")
    digest = str(item.get("document_sha256") or item.get("sha256") or "")
    doc = str(item.get("doc_id") or "")
    explicit = str(item.get("document_id") or item.get("document_scope_id") or "")
    if doc and any(row.get("id") == doc for row in rows):
        if explicit and explicit != doc:
            return Resolution("conflict")
        explicit = doc
    elif "/" in doc or "\\" in doc:
        if path and canonical_path(path) != canonical_path(doc):
            return Resolution("conflict")
        path = doc
    elif match := re.fullmatch(r"(.+)__([0-9a-f]{8})", doc):
        # Parser ID is not the catalogue ID. Require a unique matching version.
        rows = [row for row in rows if str(row.get("sha256") or "").startswith(match[2])
                and match[1].casefold() in _aliases(row.get("path")) | _aliases(row.get("name"))]
        doc = match[1]
    return resolve_document(rows, document_id=explicit, path=path, sha256=digest,
                            alias=doc or item.get("title") or item.get("name") or "")


def valid_bbox(box: Any) -> list[float] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(type(x) in (int, float) and math.isfinite(x) for x in box):
        return None
    if box[0] < 0 or box[1] < 0 or box[2] <= box[0] or box[3] <= box[1]:
        return None
    return [float(x) for x in box]


def make_occurrence_id(item: Mapping[str, Any]) -> str:
    text = str(item.get("text_raw") or item.get("quote") or item.get("text") or item.get("content") or "")
    box = valid_bbox(item.get("bbox"))
    offset = item.get("character_offset", item.get("start_offset", item.get("offset")))
    if type(offset) is not int or offset < 0:
        offset = None
    key = [
        item.get("document_id") or item.get("doc_id"), item.get("document_sha256") or item.get("sha256"),
        canonical_path(item.get("source_path")), resolve_item_page(item),
        box, offset, item.get("end_offset"), item.get("region_id"), item.get("coordinate_space") or "pdf_points_top_left",
        item.get("page_rotation", 0), item.get("extractor_version") or "",
        hashlib.sha256(text.encode("utf-8")).hexdigest(),
        (item.get("id") or item.get("chunk_id") or item.get("unit_id")) if not box and offset is None else None,
    ]
    return hashlib.sha256(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def raw_offsets(original: str, cleaned: str) -> list[int] | None:
    """Map normalized characters to the original. Return no map for an untraceable rewrite."""
    if original == cleaned:
        return list(range(len(original)))
    offsets = []
    start = 0
    for char in cleaned:
        idx = original.find(char, start)
        if idx < 0:
            return None
        offsets.append(idx)
        start = idx + 1
    return offsets
