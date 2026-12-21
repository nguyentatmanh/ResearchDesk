"""
Shared Multi-PDF Reader Pipeline for all execution mode Readers.
Provides:
  1. Multi-PDF path collection and resilient per-file ingestion (partial-failure handling).
  2. Exact-text deduplication across documents while preserving multi-source provenance.
  3. Strict preservation of primary SourceUnit context_hash for CitationAudit & ComparisonPlan.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Callable, Iterable, Mapping, Optional

from agents.agent1_retrieval.tools.semantic_pipeline import (
    DocExtractionStatus,
    canonical_doc_path,
    classify_unextracted_pdf,
)
from core.coordination import AgentDecision
from core.pdf_ingest import is_parser_error_text
from core.state import SourceUnit, compute_content_hash
from core.document_identity import physical_page
from utils.logger import logger


TextCleaner = Callable[[str], str]
PdfChunkLoader = Callable[[str], list[dict[str, Any]]]


def _normalized_stem(raw: str | None) -> str:
    if not raw:
        return ""
    stem = os.path.splitext(os.path.basename(str(raw)))[0]
    stem = re.sub(r"^(?:doc_)?[0-9a-f]{6,16}_", "", stem, flags=re.IGNORECASE)
    return stem.strip().lower()


def _safe_file_sha256(path: str, cache: dict[str, str]) -> str:
    c_path = canonical_doc_path(path)
    if c_path in cache:
        return cache[c_path]
    digest = ""
    if path and os.path.isfile(path):
        try:
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for blk in iter(lambda: fh.read(65536), b""):
                    h.update(blk)
            digest = h.hexdigest()
        except Exception:
            digest = ""
    cache[c_path] = digest
    return digest


def _parse_document_scope(document_scope: Any) -> dict[str, str]:
    """Maps explicit document_scope IDs -> canonical file paths when provided by caller/state."""
    scope_id_to_canon: dict[str, str] = {}
    if isinstance(document_scope, Mapping):
        for k, v in document_scope.items():
            if isinstance(v, str) and v.strip():
                scope_id_to_canon[str(k).strip()] = canonical_doc_path(v)
            elif isinstance(v, Mapping):
                p = v.get("source_path") or v.get("path") or v.get("file_path")
                if isinstance(p, str) and p.strip():
                    scope_id_to_canon[str(k).strip()] = canonical_doc_path(p)
    elif isinstance(document_scope, (list, tuple)):
        for entry in document_scope:
            if isinstance(entry, Mapping):
                sid = str(entry.get("doc_id") or entry.get("document_scope_id") or entry.get("id") or "").strip()
                p = entry.get("source_path") or entry.get("path") or entry.get("file_path")
                if sid and isinstance(p, str) and p.strip():
                    scope_id_to_canon[sid] = canonical_doc_path(p)
    return scope_id_to_canon


def resolve_covered_pdf_paths(
    pdf_paths: Iterable[str],
    units: Iterable[SourceUnit | Mapping[str, Any]],
    *,
    document_scope: Any = None,
) -> set[str]:
    """
    Identifies which required PDF paths are covered by `units` using strict identity priority:
      1. Explicit `document_scope` ID
      2. Canonical normalized `source_path`
      3. File content `document_sha256`
      4. `SourceUnit.provenance` entries (scope ID -> source_path -> sha256 -> unambiguous stem)
      5. `doc_id` / filename stem fallback ONLY when unambiguous across `pdf_paths`
    """
    ordered_paths = [str(p) for p in pdf_paths if isinstance(p, str) and p.strip()]
    if not ordered_paths:
        return set()

    canon_to_path: dict[str, str] = {}
    stem_counts: dict[str, int] = {}
    for p in ordered_paths:
        canon_to_path[canonical_doc_path(p)] = p
        st = _normalized_stem(p)
        if st:
            stem_counts[st] = stem_counts.get(st, 0) + 1
    unambiguous_stem_to_path: dict[str, str] = {
        _normalized_stem(p): p
        for p in ordered_paths
        if _normalized_stem(p) and stem_counts.get(_normalized_stem(p), 0) == 1
    }
    scope_id_to_canon = _parse_document_scope(document_scope)
    scope_id_to_path: dict[str, str] = {
        sid: canon_to_path[cpath]
        for sid, cpath in scope_id_to_canon.items()
        if cpath in canon_to_path
    }
    sha_cache: dict[str, str] = {}
    sha_to_paths: dict[str, list[str]] | None = None

    def _ensure_sha_index() -> dict[str, list[str]]:
        nonlocal sha_to_paths
        if sha_to_paths is None:
            sha_to_paths = {}
            for p in ordered_paths:
                dig = _safe_file_sha256(p, sha_cache)
                if dig:
                    sha_to_paths.setdefault(dig, []).append(p)
        return sha_to_paths

    covered: set[str] = set()

    def _match_record(
        *,
        scope_id: str = "",
        source_path: str = "",
        doc_sha: str = "",
        doc_id: str = "",
    ) -> bool:
        constraints = []
        if scope_id:
            constraints.append({scope_id_to_path[scope_id]} if scope_id in scope_id_to_path else set())
        if doc_id in scope_id_to_path:
            constraints.append({scope_id_to_path[doc_id]})
        if source_path:
            match = canon_to_path.get(canonical_doc_path(source_path))
            constraints.append({match} if match else set())
        if doc_sha:
            constraints.append(set(_ensure_sha_index().get(doc_sha.strip(), [])))
        if constraints:
            matches = set.intersection(*constraints)
            if len(matches) != 1:
                return False
            covered.update(matches)
            return True
        # 5. Unambiguous stem fallback ONLY when stem is unique across pdf_paths
        if doc_id:
            st = _normalized_stem(doc_id)
            if st and st in unambiguous_stem_to_path:
                covered.add(unambiguous_stem_to_path[st])
                return True
        return False

    for u in units or ():
        if isinstance(u, SourceUnit):
            meta = u.metadata if isinstance(u.metadata, Mapping) else {}
            u_scope_id = str(meta.get("document_scope_id") or "").strip()
            u_src = str(u.source_path or "").strip()
            u_sha = str(u.document_sha256 or "").strip()
            u_doc = str(u.doc_id or "").strip()
            prov = u.provenance if isinstance(u.provenance, list) else []
        elif isinstance(u, Mapping):
            meta = u.get("metadata") if isinstance(u.get("metadata"), Mapping) else {}
            u_scope_id = str(u.get("document_scope_id") or meta.get("document_scope_id") or "").strip()
            u_src = str(u.get("source_path") or "").strip()
            u_sha = str(u.get("document_sha256") or "").strip()
            u_doc = str(u.get("doc_id") or "").strip()
            prov = u.get("provenance") if isinstance(u.get("provenance"), list) else []
        else:
            continue

        _match_record(scope_id=u_scope_id, source_path=u_src, doc_sha=u_sha, doc_id=u_doc)
        # 4. Also inspect multi-source provenance entries (crucial when identical text was deduplicated across PDFs!)
        for p_entry in prov:
            if not isinstance(p_entry, Mapping):
                continue
            _match_record(
                scope_id=str(p_entry.get("document_scope_id") or "").strip(),
                source_path=str(p_entry.get("source_path") or "").strip(),
                doc_sha=str(p_entry.get("document_sha256") or "").strip(),
                doc_id=str(p_entry.get("doc_id") or "").strip(),
            )

    return covered


def find_uncovered_pdf_paths(
    pdf_paths: Iterable[str],
    units: Iterable[SourceUnit | Mapping[str, Any]],
    *,
    document_scope: Any = None,
) -> list[str]:
    """Returns required PDF paths not yet represented in `units`, preserving deterministic order."""
    ordered_paths = [str(p) for p in pdf_paths if isinstance(p, str) and p.strip()]
    if not ordered_paths:
        return []
    covered = resolve_covered_pdf_paths(ordered_paths, units, document_scope=document_scope)
    return [p for p in ordered_paths if p not in covered]


def _iter_unit_occurrences(
    unit: SourceUnit | Mapping[str, Any],
) -> list[dict[str, Any]]:
    """
    Yields independent document occurrence records for `unit`:
      1. The unit's own primary occurrence `(scope_id, source_path, doc_sha, doc_id, page_no)`.
      2. Each deduplicated provenance entry with its OWN `(scope_id, source_path, doc_sha, doc_id, page_no)`.
    Never mixes primary `doc_id` or `page_no` onto a provenance entry (or vice versa).
    """
    occurrences: list[dict[str, Any]] = []
    if isinstance(unit, SourceUnit):
        u_meta = unit.metadata if isinstance(unit.metadata, Mapping) else {}
        occurrences.append({
            "scope_id": str(u_meta.get("document_scope_id") or "").strip(),
            "source_path": str(unit.source_path or "").strip(),
            "doc_sha": str(unit.document_sha256 or "").strip(),
            "doc_id": str(unit.doc_id or "").strip(),
            "page_no": physical_page(unit.page_no),
            "is_primary": True,
        })
        provenance = unit.provenance or []
    elif isinstance(unit, Mapping):
        u_meta = unit.get("metadata") if isinstance(unit.get("metadata"), Mapping) else {}
        occurrences.append({
            "scope_id": str(unit.get("document_scope_id") or u_meta.get("document_scope_id") or "").strip(),
            "source_path": str(unit.get("source_path") or "").strip(),
            "doc_sha": str(unit.get("document_sha256") or "").strip(),
            "doc_id": str(unit.get("doc_id") or unit.get("title") or "").strip(),
            "page_no": physical_page(unit.get("page_no", unit.get("page"))),
            "is_primary": True,
        })
        provenance = unit.get("provenance") or []
    else:
        return occurrences

    for p_entry in provenance:
        if not isinstance(p_entry, Mapping):
            continue
        occurrences.append({
            "scope_id": str(p_entry.get("document_scope_id") or "").strip(),
            "source_path": str(p_entry.get("source_path") or "").strip(),
            "doc_sha": str(p_entry.get("document_sha256") or "").strip(),
            "doc_id": str(p_entry.get("doc_id") or "").strip(),
            "page_no": physical_page(p_entry.get("page_no", p_entry.get("page"))),
            "is_primary": False,
        })
    return occurrences


def _match_occurrence_owner(
    occ: Mapping[str, Any],
    ordered_paths: list[str],
    *,
    canon_to_path: dict[str, str],
    scope_id_to_path: dict[str, str],
    unambiguous_stem_to_path: dict[str, str],
    ensure_sha_index: Callable[[], dict[str, list[str]]],
) -> str | None:
    """
    Strictly resolves WHICH single PDF path in `ordered_paths` owns one occurrence record.
    Never crosses occurrences and never falls back to `ordered_paths[0]` when any identity
    signal (`source_path`, `scope_id`, `doc_sha`) is present and mismatches.
    """
    s_id = str(occ.get("scope_id") or "").strip()
    s_path = str(occ.get("source_path") or "").strip()
    s_sha = str(occ.get("doc_sha") or "").strip()
    d_id = str(occ.get("doc_id") or "").strip()

    constraints: list[set[str]] = []
    if s_id:
        constraints.append({scope_id_to_path[s_id]} if s_id in scope_id_to_path else set())
    if d_id in scope_id_to_path:
        constraints.append({scope_id_to_path[d_id]})
    if s_path:
        match = canon_to_path.get(canonical_doc_path(s_path))
        constraints.append({match} if match else set())
    if s_sha:
        constraints.append(set(ensure_sha_index().get(s_sha, [])))
    if constraints:
        matches = set.intersection(*constraints)
        return next(iter(matches)) if len(matches) == 1 else None
    if d_id:
        st = _normalized_stem(d_id)
        if st and st in unambiguous_stem_to_path:
            return unambiguous_stem_to_path[st]
    # Single-PDF safe fallback ONLY when NO identity field (`source_path`, `scope_id`, `doc_sha`) was given
    if len(ordered_paths) == 1 and not s_path and not s_id and not s_sha:
        return ordered_paths[0]
    return None


def build_pages_by_pdf(
    units: Iterable[SourceUnit | Mapping[str, Any]],
    pdf_paths: Iterable[str],
    *,
    document_scope: Any = None,
) -> dict[str, list[int]]:
    """
    Maps each PDF path in `pdf_paths` strictly to the physical page numbers covered by
    occurrences belonging to THAT exact PDF (ranked order, deduplicated).
    Never bleeds page numbers between primary and deduplicated provenance entries or across PDFs.
    """
    ordered_paths = [str(p) for p in pdf_paths if isinstance(p, str) and p.strip()]
    if not ordered_paths:
        return {}

    canon_to_path: dict[str, str] = {}
    stem_counts: dict[str, int] = {}
    for p in ordered_paths:
        canon_to_path[canonical_doc_path(p)] = p
        st = _normalized_stem(p)
        if st:
            stem_counts[st] = stem_counts.get(st, 0) + 1
    unambiguous_stem_to_path: dict[str, str] = {
        _normalized_stem(p): p
        for p in ordered_paths
        if _normalized_stem(p) and stem_counts.get(_normalized_stem(p), 0) == 1
    }
    scope_id_to_canon = _parse_document_scope(document_scope)
    scope_id_to_path: dict[str, str] = {
        sid: canon_to_path[cpath]
        for sid, cpath in scope_id_to_canon.items()
        if cpath in canon_to_path
    }
    sha_cache: dict[str, str] = {}
    sha_to_paths: dict[str, list[str]] | None = None

    def _ensure_sha_index() -> dict[str, list[str]]:
        nonlocal sha_to_paths
        if sha_to_paths is None:
            sha_to_paths = {}
            for p in ordered_paths:
                dig = _safe_file_sha256(p, sha_cache)
                if dig:
                    sha_to_paths.setdefault(dig, []).append(p)
        return sha_to_paths

    pages_by_pdf: dict[str, list[int]] = {p: [] for p in ordered_paths}
    for u in units or ():
        for occ in _iter_unit_occurrences(u):
            pno = occ.get("page_no")
            if pno is None:
                continue
            owner = _match_occurrence_owner(
                occ,
                ordered_paths,
                canon_to_path=canon_to_path,
                scope_id_to_path=scope_id_to_path,
                unambiguous_stem_to_path=unambiguous_stem_to_path,
                ensure_sha_index=_ensure_sha_index,
            )
            if owner and pno not in pages_by_pdf[owner]:
                pages_by_pdf[owner].append(pno)

    return pages_by_pdf


def resolve_canonical_doc_id(
    pdf_path: str,
    units: Iterable[SourceUnit | Mapping[str, Any]],
    *,
    pdf_paths: Optional[Iterable[str]] = None,
    document_scope: Any = None,
) -> str:
    """
    Returns the canonical `doc_id` belonging strictly to `pdf_path` by inspecting each
    occurrence (primary or deduplicated provenance) independently.
    Never borrows a sibling PDF's primary `doc_id` after text deduplication.
    """
    target_path = str(pdf_path or "").strip()
    if not target_path:
        return "extracted_tables"
    ordered_paths = list(dict.fromkeys([
        *(str(p) for p in (pdf_paths or ()) if isinstance(p, str) and p.strip()),
        target_path,
    ]))
    canon_target = canonical_doc_path(target_path)
    canon_to_path = {canonical_doc_path(p): p for p in ordered_paths}
    stem_counts: dict[str, int] = {}
    for p in ordered_paths:
        st = _normalized_stem(p)
        if st:
            stem_counts[st] = stem_counts.get(st, 0) + 1
    unambiguous_stem_to_path = {
        _normalized_stem(p): p
        for p in ordered_paths
        if _normalized_stem(p) and stem_counts.get(_normalized_stem(p), 0) == 1
    }
    scope_id_to_canon = _parse_document_scope(document_scope)
    scope_id_to_path = {
        sid: canon_to_path[cpath]
        for sid, cpath in scope_id_to_canon.items()
        if cpath in canon_to_path
    }
    sha_cache: dict[str, str] = {}
    sha_to_paths: dict[str, list[str]] | None = None

    def _ensure_sha_index() -> dict[str, list[str]]:
        nonlocal sha_to_paths
        if sha_to_paths is None:
            sha_to_paths = {}
            for p in ordered_paths:
                dig = _safe_file_sha256(p, sha_cache)
                if dig:
                    sha_to_paths.setdefault(dig, []).append(p)
        return sha_to_paths

    # 1. Explicit verified document_scope ID if provided for target_path
    for sid, cpath in scope_id_to_canon.items():
        if cpath == canon_target and sid:
            return sid

    # 2. Occurrence-exact match (returns THAT occurrence's own doc_id — primary OR provenance!)
    for u in units or ():
        for occ in _iter_unit_occurrences(u):
            owner = _match_occurrence_owner(
                occ,
                ordered_paths,
                canon_to_path=canon_to_path,
                scope_id_to_path=scope_id_to_path,
                unambiguous_stem_to_path=unambiguous_stem_to_path,
                ensure_sha_index=_ensure_sha_index,
            )
            if owner and canonical_doc_path(owner) == canon_target:
                did = str(occ.get("doc_id") or "").strip()
                if did:
                    return did

    raw_stem = os.path.splitext(os.path.basename(target_path))[0]
    cleaned = re.sub(r"^[0-9a-f]{8}_", "", raw_stem, flags=re.IGNORECASE).strip()
    return cleaned or raw_stem or "extracted_tables"


def _select_round_robin_docs(
    retrieved_docs: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """
    When ranked docs span multiple PDFs and exceed `limit`, selects chunks in round-robin
    passes across documents so no single PDF crowds out sibling PDFs within `limit`.
    """
    docs = [d for d in (retrieved_docs or []) if isinstance(d, dict)]
    if len(docs) <= limit:
        return docs

    buckets: dict[str, list[dict[str, Any]]] = {}
    bucket_order: list[str] = []
    for idx, d in enumerate(docs):
        src = str(d.get("source_path") or "").strip()
        sha = str(d.get("document_sha256") or "").strip()
        did = str(d.get("doc_id") or d.get("title") or f"doc_{idx}").strip()
        key = f"path:{canonical_doc_path(src)}" if src else (f"sha:{sha}" if sha else f"id:{did.lower()}")
        if key not in buckets:
            buckets[key] = []
            bucket_order.append(key)
        buckets[key].append(d)

    if len(bucket_order) <= 1:
        return docs[:limit]

    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < limit:
        progressed = False
        for key in bucket_order:
            grp = buckets[key]
            if depth < len(grp):
                selected.append(grp[depth])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        depth += 1
    return selected


def default_ocr_pdf_fallback(path: str, max_pages: int = 5) -> list[dict[str, Any]]:
    """
    Attempts Reader-stage OCR / figure text extraction for scanned PDFs (`OCR_REQUIRED`)
    whose native text extraction returned 0 chunks.
    """
    if not path or not os.path.isfile(path):
        return []
    chunks: list[dict[str, Any]] = []
    try:
        from agents.agent1_retrieval.tools.semantic_pipeline import extract_searchable_figure_chunks

        fig_chunks = extract_searchable_figure_chunks([path])
        if fig_chunks:
            chunks.extend(fig_chunks)
    except Exception as exc:
        logger.debug("[ReaderPipeline] Figure OCR fallback skipped for '%s': %s", path, exc)

    if chunks:
        return chunks

    try:
        import fitz
        from core.tools import ocr_pdf_page_if_needed

        doc_title = _normalized_stem(path) or "scanned_doc"
        sha = _safe_file_sha256(path, {})
        with fitz.open(path) as pdf_doc:
            for p_idx in range(min(len(pdf_doc), max_pages)):
                page = pdf_doc[p_idx]
                page_no = p_idx + 1
                ocr_info = ocr_pdf_page_if_needed(page, doc_sha256=sha or doc_title, page_no=page_no)
                ocr_txt = str((ocr_info or {}).get("text") or "").strip()
                if ocr_txt:
                    chunks.append({
                        "id": f"{doc_title}_p{page_no}_reader_ocr",
                        "chunk_id": f"{doc_title}_p{page_no}_reader_ocr",
                        "doc_id": doc_title,
                        "document_sha256": sha,
                        "page_no": page_no,
                        "text": ocr_txt,
                        "content": ocr_txt,
                        "source_path": str(path),
                        "unit_type": "ocr_scan",
                        "extraction_method": str((ocr_info or {}).get("extraction_method") or "ocr_fallback"),
                        "confidence": (ocr_info or {}).get("confidence", 0.80),
                        "ocr_engine": (ocr_info or {}).get("engine", "reader_ocr_fallback"),
                        "ocr_confidence": (ocr_info or {}).get("confidence", 0.80),
                    })
    except Exception as exc:
        logger.debug("[ReaderPipeline] Page OCR fallback failed for '%s': %s", path, exc)
    return chunks


def build_coverage_report(
    pdf_paths: Iterable[str],
    ordered_units: Iterable[SourceUnit | Mapping[str, Any]],
    failed_pdfs: Iterable[Mapping[str, Any]] = (),
    *,
    doc_statuses: Optional[list[dict[str, Any]]] = None,
    document_scope: Any = None,
    query: str = "",
    required_entities: Optional[Iterable[str]] = None,
    sub_queries: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """
    Separates `document_coverage` (fraction of required PDFs represented by >=1 SourceUnit)
    from `evidence_coverage` (fraction of query target entities/terms present in extracted units).
    """
    ordered_paths = [str(p) for p in pdf_paths if isinstance(p, str) and p.strip()]
    units_list = list(ordered_units or ())
    covered_set = resolve_covered_pdf_paths(ordered_paths, units_list, document_scope=document_scope)
    covered_pdfs = [p for p in ordered_paths if p in covered_set]
    uncovered_pdfs = [p for p in ordered_paths if p not in covered_set]
    doc_coverage = round(len(covered_pdfs) / float(len(ordered_paths)), 4) if ordered_paths else 1.0

    # Build normalized evidence text blob from all extracted SourceUnits
    unit_texts: list[str] = []
    for u in units_list:
        txt = u.text if isinstance(u, SourceUnit) else str(u.get("text") or u.get("content") or "")
        if txt.strip():
            unit_texts.append(txt.lower())
    evidence_blob = "\n".join(unit_texts)

    req_ents = [
        str(e).strip()
        for e in (required_entities or ())
        if isinstance(e, str) and len(str(e).strip()) >= 2
    ]
    if req_ents:
        targets = list(dict.fromkeys(req_ents))
    else:
        combined_q = " ".join([str(query or ""), *(str(sq) for sq in (sub_queries or ()) if sq)])
        targets = sorted(_content_tokens(combined_q))[:12]

    matched_targets: list[str] = []
    missing_targets: list[str] = []
    if not unit_texts:
        missing_targets = list(targets)
        evidence_coverage = 0.0
    elif not targets:
        evidence_coverage = 1.0
    else:
        for tgt in targets:
            tgt_low = tgt.lower()
            if tgt_low in evidence_blob:
                matched_targets.append(tgt)
            else:
                toks = [t for t in re.findall(r"[a-zA-ZÀ-ỹ0-9_-]{3,}", tgt_low)]
                if toks and all(t in evidence_blob for t in toks):
                    matched_targets.append(tgt)
                else:
                    missing_targets.append(tgt)
        evidence_coverage = round(len(matched_targets) / float(len(targets)), 4)

    return {
        "required_pdf_count": len(ordered_paths),
        "covered_pdf_count": len(covered_pdfs),
        "document_coverage": doc_coverage,
        "evidence_coverage": evidence_coverage,
        "covered_pdfs": covered_pdfs,
        "uncovered_pdfs": uncovered_pdfs,
        "failed_pdfs": [dict(f) for f in (failed_pdfs or ()) if isinstance(f, Mapping)],
        "doc_statuses": list(doc_statuses or []),
        "matched_targets": matched_targets,
        "missing_targets": missing_targets,
        "extraction_quality": build_extraction_quality_report(units_list),
    }


def build_extraction_quality_report(
    units: Iterable[Any],
    *,
    low_confidence_threshold: float = 0.75,
) -> dict[str, Any]:
    """
    Aggregates canonical Document Intelligence telemetry (`extraction_method`, `unit_type`,
    calibrated `confidence`, and low-confidence unit IDs) uniformly across all 6 Reader modes.
    """
    by_type: dict[str, int] = {}
    by_method: dict[str, int] = {}
    confs: list[float] = []
    low_conf_ids: list[str] = []
    total = 0
    for u in units or ():
        if isinstance(u, SourceUnit):
            uid = u.id
            utype = str(u.unit_type or "text")
            method = str(u.extraction_method or "native_text")
            conf = float(u.confidence if u.confidence is not None else 1.0)
        elif isinstance(u, Mapping):
            uid = str(u.get("id") or "")
            utype = str(u.get("unit_type") or "text")
            method = str(u.get("extraction_method") or "native_text")
            try:
                conf = float(u.get("confidence", 1.0))
            except (TypeError, ValueError):
                conf = 1.0
        else:
            continue
        total += 1
        by_type[utype] = by_type.get(utype, 0) + 1
        by_method[method] = by_method.get(method, 0) + 1
        confs.append(conf)
        if conf < low_confidence_threshold and uid:
            low_conf_ids.append(uid)
    return {
        "total_units": total,
        "by_unit_type": dict(sorted(by_type.items())),
        "by_extraction_method": dict(sorted(by_method.items())),
        "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
        "min_confidence": round(min(confs), 4) if confs else 0.0,
        "low_confidence_threshold": low_confidence_threshold,
        "low_confidence_count": len(low_conf_ids),
        "low_confidence_unit_ids": low_conf_ids,
    }


def merge_reader_document_schema(
    state: Mapping[str, Any],
    base_schema: dict[str, Any],
    coverage_report: dict[str, Any],
) -> dict[str, Any]:
    """Preserves prior `document_schema` metadata (e.g. `retrieval_scope`) and merges Reader coverage & extraction quality."""
    existing = dict(state.get("document_schema") or {}) if isinstance(state.get("document_schema"), Mapping) else {}
    existing.update(base_schema)
    existing["coverage_report"] = coverage_report
    existing["document_coverage"] = coverage_report["document_coverage"]
    existing["evidence_coverage"] = coverage_report["evidence_coverage"]
    if coverage_report.get("doc_statuses"):
        existing["doc_statuses"] = coverage_report["doc_statuses"]
    if isinstance(coverage_report.get("extraction_quality"), Mapping):
        existing["extraction_quality"] = dict(coverage_report["extraction_quality"])
    return existing


def collect_unique_pdf_paths(
    pdf_path: Optional[str],
    pdf_paths: Optional[Iterable[Any]] = None,
) -> list[str]:
    """Returns deduplicated PDF paths in deterministic order."""
    ordered: list[str] = []
    raw_items: list[Any] = []
    if pdf_path:
        raw_items.append(pdf_path)
    if pdf_paths:
        raw_items.extend(pdf_paths)
    for item in raw_items:
        if isinstance(item, str) and item.strip() and item not in ordered:
            ordered.append(item)
    return ordered


def merge_or_append_unit(
    unit: SourceUnit,
    units_by_content_hash: dict[str, SourceUnit],
    ordered_units: list[SourceUnit],
) -> bool:
    """
    Appends `unit` if its normalized content is new, or merges its provenance into the
    existing identical-text SourceUnit. Returns True when merged as a duplicate.
    """
    c_hash = compute_content_hash(unit.text)
    existing = units_by_content_hash.get(c_hash)
    if existing is not None:
        existing.merge_provenance(unit)
        return True
    units_by_content_hash[c_hash] = unit
    ordered_units.append(unit)
    return False


def build_source_units_from_docs(
    retrieved_docs: list[dict[str, Any]],
    *,
    limit: int = 16,
    text_cleaner: Optional[TextCleaner] = None,
    deduplicate: bool = True,
    required_pdf_paths: Optional[Iterable[str]] = None,
) -> tuple[list[SourceUnit], dict[str, SourceUnit], set[int], int, int]:
    """
    Converts ranked retrieved chunks into SourceUnits with optional exact-text deduplication,
    round-robin per-PDF quota preservation (when multiple PDFs compete for `limit` slots),
    and multi-source provenance preservation.
    Returns (ordered_units, units_by_content_hash, pages_covered, merged_duplicates, next_offset).
    """
    ordered: list[SourceUnit] = []
    by_hash: dict[str, SourceUnit] = {}
    pages_covered: set[int] = set()
    merged_count = 0
    curr_offset = 0

    raw_docs = list(retrieved_docs or [])
    req_list = [p for p in (required_pdf_paths or ()) if isinstance(p, str) and p.strip()]
    if deduplicate and len(raw_docs) > limit and (len(req_list) != 1):
        selected_docs = _select_round_robin_docs(raw_docs, limit=limit)
    else:
        selected_docs = raw_docs[:limit]

    for idx, doc in enumerate(selected_docs):
        if not isinstance(doc, dict):
            continue
        original = str(doc.get("text_raw") or doc.get("text") or doc.get("content") or "")
        raw_text = str(doc.get("text") or doc.get("content") or "").strip()
        if is_parser_error_text(raw_text):
            continue
        clean_text = text_cleaner(raw_text) if text_cleaner else raw_text
        if not clean_text or is_parser_error_text(clean_text):
            continue

        doc_id = str(doc.get("doc_id") or doc.get("title") or f"doc_{idx + 1}")
        page_no = physical_page(doc.get("page_no", doc.get("page")))
        if page_no is not None:
            pages_covered.add(page_no)

        orig_offset = doc.get("character_offset")
        if orig_offset is None:
            orig_offset = doc.get("start_offset")
        if orig_offset is None:
            orig_offset = doc.get("offset")
        unit_offset = int(orig_offset) if orig_offset is not None else curr_offset

        extra_meta = {
            k: doc[k]
            for k in (
                "document_scope_id", "latex", "equation", "equation_number", "variable_definitions",
                "domain_constraints", "equation_components", "equation_metadata",
                "table_metadata", "diagram_metadata", "chart_metadata", "figure_metadata",
                "needs_vision_verification", "vision_verification",
                "figure_id", "ocr_engine", "ocr_confidence",
            )
            if k in doc and doc[k] is not None
        }
        if isinstance(doc.get("metadata"), Mapping):
            for mk, mv in doc["metadata"].items():
                if mv is not None and mk not in extra_meta:
                    extra_meta[mk] = mv
        raw_method = str(doc.get("extraction_method") or extra_meta.get("extraction_method") or "")
        raw_conf = doc.get("confidence")
        if raw_conf is None:
            raw_conf = extra_meta.get("confidence")
        unit = SourceUnit(
            id=str(doc.get("id") or f"{doc_id}_p{page_no}_u{idx + 1}"),
            text=clean_text,
            doc_id=doc_id,
            page_no=page_no,
            bbox=doc.get("bbox"),
            character_offset=unit_offset if orig_offset is not None else None,
            text_raw=original,
            provenance=list(doc.get("provenance") or []),
            unit_type=str(doc.get("unit_type") or "text"),
            document_sha256=str(doc.get("document_sha256") or ""),
            page_rotation=int(doc.get("page_rotation") or 0),
            coordinate_space=str(doc.get("coordinate_space") or "pdf_points_top_left"),
            extractor_version=str(doc.get("extractor_version") or ""),
            source_path=doc.get("source_path"),
            extraction_method=raw_method,
            confidence=raw_conf,
            metadata=extra_meta,
        )
        if deduplicate:
            if merge_or_append_unit(unit, by_hash, ordered):
                merged_count += 1
        else:
            ordered.append(unit)
        curr_offset = unit_offset + len(clean_text) + 1

    return ordered, by_hash, pages_covered, merged_count, curr_offset


def ingest_pdf_fallbacks(
    pdf_paths: list[str],
    *,
    ordered_units: list[SourceUnit],
    units_by_content_hash: dict[str, SourceUnit],
    pages_covered: set[int],
    curr_offset: int,
    chunk_loader: PdfChunkLoader,
    text_cleaner: Optional[TextCleaner] = None,
    max_units_per_pdf: int = 10,
    deduplicate: bool = True,
    ocr_fallback_loader: Optional[PdfChunkLoader] = None,
    doc_statuses: Optional[list[dict[str, Any]]] = None,
) -> tuple[list[dict[str, str]], int, int]:
    """
    Resiliently ingests uncovered PDFs with 5-state per-document lifecycle tracking:
      - `TEXT_EXTRACTED`: native text extracted.
      - `OCR_REQUIRED` -> attempts OCR/Vision fallback -> transitions to `OCR_COMPLETED` or `OCR_FAILED`.
      - `PARSE_ERROR`: missing or corrupted PDF recorded in `failed_pdfs` without aborting valid siblings.
    Returns (failed_pdfs, merged_duplicates, next_offset).
    """
    failed_pdfs: list[dict[str, str]] = []
    merged_count = 0
    sha_cache: dict[str, str] = {}
    effective_ocr_loader = ocr_fallback_loader or default_ocr_pdf_fallback

    def _record_status(path_str: str, status: DocExtractionStatus, reason: str, unit_count: int = 0) -> None:
        if doc_statuses is None:
            return
        c_path = canonical_doc_path(path_str)
        for existing in doc_statuses:
            if existing.get("canonical_path") == c_path:
                existing["status"] = status.value
                existing["reason"] = reason
                existing["unit_count"] = unit_count
                return
        doc_statuses.append({
            "path": path_str,
            "canonical_path": c_path,
            "status": status.value,
            "reason": reason,
            "unit_count": unit_count,
        })

    for path in pdf_paths:
        path_str = str(path or "")
        if not path_str or not os.path.exists(path_str):
            failed_pdfs.append({"path": path_str, "error": "file_not_found", "status": DocExtractionStatus.PARSE_ERROR.value})
            _record_status(path_str, DocExtractionStatus.PARSE_ERROR, "file_not_found")
            continue

        used_ocr = False
        try:
            chunks = chunk_loader(path_str)
        except Exception as exc:
            logger.warning("[ReaderPipeline] Failed to parse PDF '%s': %s", path_str, exc)
            failed_pdfs.append({"path": path_str, "error": str(exc), "status": DocExtractionStatus.PARSE_ERROR.value})
            _record_status(path_str, DocExtractionStatus.PARSE_ERROR, f"loader_error:{type(exc).__name__}")
            continue

        if not chunks:
            cls_status, cls_reason = classify_unextracted_pdf(path_str)
            if cls_status == DocExtractionStatus.OCR_REQUIRED:
                try:
                    ocr_chunks = effective_ocr_loader(path_str)
                except Exception as exc:
                    logger.warning("[ReaderPipeline] OCR fallback failed for '%s': %s", path_str, exc)
                    ocr_chunks = []
                if ocr_chunks:
                    chunks = ocr_chunks
                    used_ocr = True
                else:
                    failed_pdfs.append({
                        "path": path_str,
                        "error": "ocr_fallback_yielded_no_text",
                        "status": DocExtractionStatus.OCR_FAILED.value,
                    })
                    _record_status(path_str, DocExtractionStatus.OCR_FAILED, "ocr_fallback_yielded_no_text")
                    continue
            else:
                failed_pdfs.append({
                    "path": path_str,
                    "error": cls_reason or "no_extractable_text",
                    "status": DocExtractionStatus.PARSE_ERROR.value,
                })
                _record_status(path_str, DocExtractionStatus.PARSE_ERROR, cls_reason or "parse_error")
                continue

        fallback_doc_id = os.path.splitext(os.path.basename(path_str))[0]
        file_sha = _safe_file_sha256(path_str, sha_cache)
        added_or_merged = 0
        for idx, ch in enumerate(chunks[:max_units_per_pdf]):
            if isinstance(ch, SourceUnit):
                raw_text = ch.text
                doc_id = ch.doc_id or fallback_doc_id
                page_no = ch.page_no
                uid = ch.id or f"u_{len(ordered_units) + 1}"
                bbox = ch.bbox
                orig_offset = ch.character_offset
            elif isinstance(ch, dict):
                raw_text = str(ch.get("text") or ch.get("content") or "").strip()
                doc_id = str(ch.get("doc_id") or fallback_doc_id)
                page_no = physical_page(ch.get("page_no", ch.get("page")))
                uid = str(ch.get("id") or f"{doc_id}_p{page_no}_u{idx + 1}")
                bbox = ch.get("bbox")
                orig_offset = ch.get("character_offset", ch.get("start_offset", ch.get("offset")))
            else:
                continue

            clean_text = text_cleaner(raw_text) if text_cleaner else raw_text.strip()
            if not clean_text or is_parser_error_text(clean_text):
                continue
            if page_no is not None:
                pages_covered.add(page_no)
            unit_offset = int(orig_offset) if orig_offset is not None else curr_offset
            fb_meta = (
                {
                    k: ch[k]
                    for k in (
                        "document_scope_id", "latex", "equation", "equation_number", "variable_definitions",
                        "domain_constraints", "equation_components", "equation_metadata",
                        "table_metadata", "diagram_metadata", "chart_metadata",
                        "figure_id", "ocr_engine", "ocr_confidence",
                    )
                    if k in ch and ch[k] is not None
                }
                if isinstance(ch, dict)
                else dict(getattr(ch, "metadata", None) or {})
            )
            data = ch if isinstance(ch, dict) else vars(ch)
            ch_sha = str(data.get("document_sha256") or file_sha or "")
            if file_sha and file_sha != ch_sha:
                continue
            fb_meta.update(data.get("metadata") or {})
            fb_method = str(
                (ch.get("extraction_method") if isinstance(ch, dict) else getattr(ch, "extraction_method", ""))
                or fb_meta.get("extraction_method")
                or ""
            )
            fb_conf = ch.get("confidence") if isinstance(ch, dict) else getattr(ch, "confidence", None)
            if fb_conf is None:
                fb_conf = fb_meta.get("confidence")
            unit = SourceUnit(
                id=uid,
                text=clean_text,
                doc_id=doc_id,
                page_no=page_no,
                bbox=bbox,
                character_offset=unit_offset if orig_offset is not None else None,
                text_raw=data.get("text_raw") or data.get("text") or raw_text,
                coordinate_space=str(data.get("coordinate_space") or "pdf_points_top_left"),
                extractor_version=str(data.get("extractor_version") or ""),
                unit_type=str(data.get("unit_type") or ("ocr_scan" if used_ocr else "text")),
                document_sha256=ch_sha,
                page_rotation=int((ch.get("page_rotation") if isinstance(ch, dict) else getattr(ch, "page_rotation", 0)) or 0),
                source_path=path_str,
                extraction_method=fb_method,
                confidence=fb_conf,
                metadata=fb_meta,
            )
            if deduplicate:
                if merge_or_append_unit(unit, units_by_content_hash, ordered_units):
                    merged_count += 1
            else:
                ordered_units.append(unit)
            added_or_merged += 1
            curr_offset = unit_offset + len(clean_text) + 1

        if added_or_merged > 0:
            is_ocr_status = used_ocr or all(
                str((c.get("unit_type") if isinstance(c, dict) else getattr(c, "unit_type", "")) or "").lower() == "ocr_scan"
                for c in chunks[:max_units_per_pdf]
            )
            _record_status(
                path_str,
                DocExtractionStatus.OCR_COMPLETED if is_ocr_status else DocExtractionStatus.TEXT_EXTRACTED,
                "reader_ocr_fallback_ok" if is_ocr_status else "reader_fallback_ok",
                added_or_merged,
            )
        else:
            st = DocExtractionStatus.OCR_FAILED if used_ocr else DocExtractionStatus.PARSE_ERROR
            err = "ocr_fallback_yielded_no_valid_units" if used_ocr else "no_valid_units_after_sanitization"
            failed_pdfs.append({"path": path_str, "error": err, "status": st.value})
            _record_status(path_str, st, err)

    return failed_pdfs, merged_count, curr_offset


_QUERY_TABLE_REF_RE = re.compile(
    r"\b(?:table|tab\.?|bảng|bang)\s*([A-Z]?\d+(?:[.-]\d+)*)\b",
    re.IGNORECASE,
)
_CROSS_REF_TABLE_RE = re.compile(
    r"(?:see|shown\s+in|reported\s+in|presented\s+in|listed\s+in|summarized\s+in|"
    r"detailed\s+in|refer\s+to|as\s+in|given\s+in|found\s+in|"
    r"xem(?:\s+chi\s+tiết)?(?:\s+(?:ở|trong|tại))?|"
    r"trình\s+bày\s+(?:ở|trong|tại)|nêu\s+(?:ở|trong|tại)|cho\s+(?:ở|trong|tại)|"
    r"liệt\s+kê\s+(?:ở|trong|tại)|tham\s+khảo)\s+"
    r"(?:table|tab\.?|bảng|bang)\s*([A-Z]?\d+(?:[.-]\d+)*)\b",
    re.IGNORECASE,
)
_TABLE_DECISION_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "what", "which", "where",
        "when", "how", "are", "was", "were", "does", "did", "can", "into", "about",
        "table", "tab", "bảng", "bang", "see", "xem", "trong", "của", "cho", "với",
        "các", "những", "một", "bao", "nhiêu", "giá", "trị", "value", "values",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-ZÀ-ỹ0-9_-]{3,}", (text or "").lower())
        if tok not in _TABLE_DECISION_STOPWORDS
    }


_TABLE_SPECIFIC_COLUMNS = frozenset(
    {
        "p99", "p95", "p90", "p50", "wer", "cer", "bleu", "rouge", "f1",
        "ndcg", "mrr", "qps", "tps", "vram", "co2", "rmse", "mae", "mse", "fps",
    }
)
_TABLE_METRIC_ALIASES: dict[str, set[str]] = {
    "latency": {"latency", "độ trễ", "ms", "msec", "p99", "p95", "p50"},
    "độ trễ": {"latency", "độ trễ", "ms", "msec", "p99", "p95", "p50"},
    "accuracy": {"accuracy", "acc", "độ chính xác", "%"},
    "độ chính xác": {"accuracy", "acc", "độ chính xác", "%"},
    "precision": {"precision", "độ chính xác dương"},
    "recall": {"recall", "độ phủ"},
    "throughput": {"throughput", "qps", "tps", "tok/s", "tokens/s", "thông lượng"},
    "memory": {"memory", "vram", "ram", "gb", "mb", "bộ nhớ"},
    "vram": {"vram", "gpu memory", "memory", "gb", "mb"},
    "carbon": {"carbon", "co2", "kg"},
    "energy": {"energy", "power", "kwh", "kw", "watt", "điện năng"},
    "error": {"error", "wer", "cer", "loss", "mse", "rmse", "mae", "tỷ lệ lỗi"},
}
_TABLE_PHYSICAL_UNITS = frozenset({"ms", "gb", "mb", "kb", "kg", "kwh", "mg/l", "qps", "tps", "km/h", "%"})
_TABLE_ENTITY_STOPWORDS = frozenset(
    {
        "what", "which", "where", "when", "who", "how", "does", "did", "was", "were", "are", "is",
        "the", "for", "with", "from", "under", "over", "into", "about", "exact", "empirical",
        "table", "tab", "bảng", "bang", "page", "trang", "section", "figure", "fig", "hình",
        "production", "traffic", "load", "benchmark", "benchmarks", "evaluation", "experiment",
        "study", "paper", "report", "result", "results", "value", "values", "score", "scores",
        "rate", "ratio", "metric", "metrics", "measurement", "measurements", "system", "model",
        "method", "engine", "dataset", "split", "splits", "test", "train", "validation",
        "latency", "accuracy", "precision", "recall", "throughput", "memory", "vram", "carbon",
        "footprint", "energy", "error", "loss", "cost", "time", "speed", "flow", "drip",
        "irrigation", "cho", "biết", "giá", "trị", "trong", "của", "báo", "cáo", "tài", "liệu",
        "p99", "p95", "p90", "p50", "wer", "cer", "bleu", "rouge", "f1", "ndcg", "mrr", "qps",
        "tps", "co2", "rmse", "mae", "mse", "fps", "ms", "gb", "mb", "kg", "kwh",
    }
)


def _extract_table_query_requirements(query: str) -> dict[str, Any]:
    q = str(query or "").strip()
    if not q:
        return {"specific_columns": set(), "metric_groups": {}, "entities": set(), "units": set()}
    q_l = q.lower()
    words = re.findall(r"[a-zA-ZÀ-ỹ0-9_/-]+", q_l)
    word_set = set(words)

    specific_columns = {w for w in word_set if w in _TABLE_SPECIFIC_COLUMNS}
    metric_groups: dict[str, set[str]] = {}
    for key, aliases in _TABLE_METRIC_ALIASES.items():
        if re.search(rf"\b{re.escape(key)}\b", q_l):
            metric_groups[key] = aliases

    units: set[str] = set()
    if "%" in q:
        units.add("%")
    for u in _TABLE_PHYSICAL_UNITS:
        if u != "%" and re.search(rf"\b{re.escape(u)}\b", q_l):
            units.add(u)

    # Extract distinctive target row/entity identifiers (e.g. Hybrid-X, Vector-Q, Sparse-K, Model Orion)
    entities: set[str] = set()
    # 1. Hyphenated / versioned technical identifiers anywhere in query (e.g. Hybrid-X, GPT-3, Baseline-V1)
    for m in re.finditer(r"\b[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9]+\b", q):
        tok = m.group(0).lower()
        if tok not in _TABLE_ENTITY_STOPWORDS:
            entities.add(tok)
    # 2. Capitalized proper nouns not at position 0 (ignoring Table/Bảng/Section headers)
    for m in re.finditer(r"\b[A-ZĐ][A-Za-zÀ-ỹ0-9_-]{2,}\b", q):
        if m.start() == 0:
            continue
        tok = m.group(0).lower()
        if tok in _TABLE_ENTITY_STOPWORDS or tok in _TABLE_SPECIFIC_COLUMNS:
            continue
        # Skip single word right before table/section number (e.g. 'Table 4')
        entities.add(tok)

    return {
        "specific_columns": specific_columns,
        "metric_groups": metric_groups,
        "entities": entities,
        "units": units,
    }


def _canonical_unit_doc_key(unit: dict[str, Any]) -> str:
    """Return a stable normalized document identifier for grouping units by source PDF."""
    raw_path = str(unit.get("source_path") or "").strip()
    if raw_path:
        try:
            return os.path.normcase(os.path.abspath(raw_path))
        except Exception:
            return raw_path.lower()
    raw_doc = str(unit.get("doc_id") or "").strip()
    return raw_doc.lower() if raw_doc else ""


def _entity_in_context(entity: str, context_l: str) -> bool:
    """Case-insensitive entity check tolerating hyphen/underscore/space filename variants."""
    if not entity or not context_l:
        return False
    ent = entity.lower()
    if ent in context_l:
        return True
    if "-" in ent:
        if ent.replace("-", "_") in context_l or ent.replace("-", " ") in context_l:
            return True
    if "_" in ent:
        if ent.replace("_", "-") in context_l or ent.replace("_", " ") in context_l:
            return True
    return False


def _extract_doc_identity_context(unit_list: list[dict[str, Any]], target_doc_key: str) -> str:
    """
    Collect document-level identity markers (`doc_id`, normalized filename stem, and page-1 title line)
    for `target_doc_key`. Intentionally excludes arbitrary body cross-reference sentences so a
    single-document table missing a requested row entity still triggers recovery.
    """
    if not target_doc_key:
        return ""
    parts: list[str] = []
    for unit in unit_list:
        if _canonical_unit_doc_key(unit) != target_doc_key:
            continue
        doc_id = str(unit.get("doc_id") or "").strip()
        if doc_id:
            parts.append(doc_id)
            stem = _normalized_stem(doc_id)
            if stem:
                parts.append(stem)
        src_path = str(unit.get("source_path") or "").strip()
        if src_path:
            stem = _normalized_stem(src_path)
            if stem:
                parts.append(stem)
        try:
            page_no = int(unit.get("page_no") or 0)
        except (TypeError, ValueError):
            page_no = 0
        if page_no == 1:
            txt = str(unit.get("text") or unit.get("content") or "")
            for ln in txt.splitlines():
                clean_ln = ln.strip()
                if not clean_ln:
                    continue
                low_ln = clean_ln.lower()
                if not low_ln.startswith(("table ", "tab.", "bảng ", "bang ", "figure ", "fig.", "hình ", "section ")):
                    parts.append(clean_ln[:200])
                break
    return " \n ".join(dict.fromkeys(p for p in parts if p)).lower()


def _extract_other_docs_context(unit_list: list[dict[str, Any]], exclude_doc_key: str) -> str:
    """Collect text and identity markers from OTHER documents in a multi-document comparison."""
    parts: list[str] = []
    for unit in unit_list:
        u_key = _canonical_unit_doc_key(unit)
        if not u_key or u_key == exclude_doc_key:
            continue
        doc_id = str(unit.get("doc_id") or "").strip()
        if doc_id:
            parts.append(doc_id)
            stem = _normalized_stem(doc_id)
            if stem:
                parts.append(stem)
        src_path = str(unit.get("source_path") or "").strip()
        if src_path:
            stem = _normalized_stem(src_path)
            if stem:
                parts.append(stem)
        txt = str(unit.get("text") or unit.get("content") or "").strip()
        if txt:
            parts.append(txt)
    return " \n ".join(parts).lower()


def _table_region_matches_query(
    table_text: str,
    query: str,
    *,
    same_doc_context: str = "",
    all_units_context: str = "",
    multi_doc: bool = False,
) -> tuple[bool, list[str]]:
    reqs = _extract_table_query_requirements(query)
    if not any(reqs.values()):
        return True, []

    txt_l = (table_text or "").lower()
    same_doc_l = (same_doc_context or "").lower()
    all_units_l = (all_units_context or "").lower()
    missing: list[str] = []

    for col in sorted(reqs["specific_columns"]):
        if not re.search(rf"\b{re.escape(col)}\b", txt_l):
            missing.append(col)

    for m_name, aliases in sorted(reqs["metric_groups"].items()):
        if not any(
            (alias == "%" and "%" in txt_l)
            or (alias != "%" and re.search(rf"\b{re.escape(alias)}\b", txt_l))
            for alias in aliases
        ):
            missing.append(m_name)

    for ent in sorted(reqs["entities"]):
        if _entity_in_context(ent, txt_l):
            continue
        if same_doc_l and _entity_in_context(ent, same_doc_l):
            continue
        if multi_doc and all_units_l and _entity_in_context(ent, all_units_l):
            continue
        missing.append(ent)

    for u in sorted(reqs["units"]):
        if u == "%":
            if "%" not in txt_l:
                missing.append("%")
        elif not re.search(rf"\b{re.escape(u)}\b", txt_l):
            missing.append(u)

    return len(missing) == 0, list(dict.fromkeys(missing))


def inspect_table_completeness(
    units: Iterable[dict[str, Any]],
    table_id: str,
    *,
    query: str = "",
) -> tuple[bool, list[str]]:
    """
    Checks whether `units` contains structured tabular data for `table_id` AND (when `query`
    specifies target rows/entities, columns/metrics, or units) whether that table actually
    covers the requested cells rather than being a same-numbered table with unrelated content
    or missing columns (e.g. `p50` present but `p99` absent).

    Entity checks are document-context aware:
      - An entity matching the paper's own `doc_id`/filename/page-1 title (e.g. `Borealis-RAG`
        for `borealis_rag.pdf`'s Table 1) does not require repeating the paper title inside table cells.
      - In multi-document comparisons (`>= 2` distinct PDFs in `units`), entities belonging to
        and already covered by OTHER documents do not falsely fail the current document's table.
      - Specific columns (`p99`, `p50`, ...), metric groups, and physical units are always
        enforced strictly on the table region itself.

    Returns `(is_complete, missing_cell_requirements)`.
    """
    tid = str(table_id or "").strip()
    if not tid:
        return False, []
    ref_pat = re.compile(rf"\b(?:table|tab\.?|bảng|bang)\s*{re.escape(tid)}\b", re.IGNORECASE)
    caption_pat = re.compile(rf"\b(?:table|tab\.?|bảng|bang)\s*{re.escape(tid)}\s*[:.\-–]", re.IGNORECASE)

    unit_list = [u for u in units if isinstance(u, dict)]
    doc_keys = {k for k in (_canonical_unit_doc_key(u) for u in unit_list) if k}
    multi_doc = len(doc_keys) >= 2
    doc_identity_cache: dict[str, str] = {}
    other_docs_cache: dict[str, str] = {}

    best_missing: list[str] | None = None

    for unit in unit_list:
        txt = str(unit.get("text") or unit.get("content") or "")
        if not txt.strip():
            continue
        meta = unit.get("table_metadata") if isinstance(unit.get("table_metadata"), dict) else {}
        caption = str(meta.get("caption") or "")
        u_type = str(unit.get("unit_type") or "text").lower()

        mentions_table = bool(ref_pat.search(caption) or ref_pat.search(txt))
        if not mentions_table:
            continue

        candidate_table_text: str | None = None
        pipe_lines = [ln for ln in txt.splitlines() if ln.count("|") >= 2]
        if u_type == "table" and (pipe_lines or re.search(r"\d+(?:[.,]\d+)?", txt)):
            candidate_table_text = f"{caption}\n{txt}".strip()
        elif len(pipe_lines) >= 2:
            candidate_table_text = f"{caption}\n{txt}".strip()
        else:
            cap_match = caption_pat.search(txt)
            if cap_match is not None:
                after_caption = txt[cap_match.end():]
                numeric_cells = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", after_caption)
                non_caption_lines = [ln.strip() for ln in after_caption.splitlines() if ln.strip()]
                if len(numeric_cells) >= 2 or (
                    non_caption_lines and any(("\t" in ln or "  " in ln or "|" in ln) for ln in non_caption_lines) and numeric_cells
                ):
                    candidate_table_text = f"{caption}\n{txt[cap_match.start():]}".strip()

        if candidate_table_text is None:
            # Inline direct numeric measurement alongside Table N (NOT a 'see Table N' pointer!)
            for sent in re.split(r"(?<=[.!?])\s+|\n+", txt):
                if not ref_pat.search(sent) or _CROSS_REF_TABLE_RE.search(sent):
                    continue
                cleaned_no_tid = ref_pat.sub(" ", sent)
                if re.search(r"\b\d+(?:[.,]\d+)?\s*(?:%|ms|s|sec|mb|gb|kb|hz|mhz|ghz|bleu|f1|x)\b|\b\d+\.\d+\b", cleaned_no_tid, re.IGNORECASE):
                    candidate_table_text = sent
                    break

        if candidate_table_text is None:
            continue

        u_doc_key = _canonical_unit_doc_key(unit)
        if u_doc_key not in doc_identity_cache:
            doc_identity_cache[u_doc_key] = _extract_doc_identity_context(unit_list, u_doc_key)
        same_doc_ctx = doc_identity_cache[u_doc_key]

        other_docs_ctx = ""
        if multi_doc:
            if u_doc_key not in other_docs_cache:
                other_docs_cache[u_doc_key] = _extract_other_docs_context(unit_list, u_doc_key)
            other_docs_ctx = other_docs_cache[u_doc_key]

        ok, missing_parts = _table_region_matches_query(
            candidate_table_text,
            query,
            same_doc_context=same_doc_ctx,
            all_units_context=other_docs_ctx,
            multi_doc=multi_doc,
        )
        if ok:
            return True, []
        if best_missing is None or len(missing_parts) < len(best_missing):
            best_missing = missing_parts

    return False, (best_missing or [])


def has_structured_table(units: Iterable[dict[str, Any]], table_id: str, *, query: str = "") -> bool:
    """
    Returns True if `units` already contains structured tabular content (or an inline numeric
    result directly answering) for `table_id` AND covers the row/column/metric/unit requested
    in `query` (when `query` is provided).
    """
    ok, _ = inspect_table_completeness(units, table_id, query=query)
    return ok


def extract_referenced_table_ids(query: str, units: Iterable[dict[str, Any]]) -> list[str]:
    """
    Extracts ordered table identifiers referenced either directly in `query`
    or via query-relevant cross-references inside `units` (e.g. 'see Table 4', 'xem Bảng 4').
    """
    ordered: list[str] = []
    q_text = str(query or "").strip()
    q_tokens = _content_tokens(q_text)

    for m in _QUERY_TABLE_REF_RE.finditer(q_text):
        tid = m.group(1).strip()
        if tid and tid.lower() not in {x.lower() for x in ordered}:
            ordered.append(tid)

    unit_list = [u for u in units if isinstance(u, dict)]
    for unit in unit_list:
        txt = str(unit.get("text") or unit.get("content") or "")
        if not txt.strip():
            continue
        for sent in re.split(r"(?<=[.!?])\s+|\n+", txt):
            matches = list(_CROSS_REF_TABLE_RE.finditer(sent))
            if not matches:
                continue
            sent_tokens = _content_tokens(sent)
            overlap = bool(q_tokens & sent_tokens)
            # Only trigger on cross-references relevant to the user's question (or when query is broad/short)
            if not overlap and len(q_tokens) >= 2 and len(unit_list) > 2:
                continue
            for m in matches:
                tid = m.group(1).strip()
                if tid and tid.lower() not in {x.lower() for x in ordered}:
                    ordered.append(tid)
    return ordered


def evaluate_reader_table_completeness(
    state: dict[str, Any],
    source_units: list[dict[str, Any]],
    *,
    allow_handoff: bool = True,
) -> tuple[AgentDecision | None, list[str]]:
    """
    Local deterministic check (zero extra LLM calls) for missing referenced tables in Reader output.
    Returns `(agent_decision_or_none, unresolved_table_labels)`:
      - When all referenced tables are already present -> `(None, [])` (zero unnecessary handoff).
      - When a referenced table is missing and retrieval may still fetch it -> `(AgentDecision, [])`.
      - When a referenced table is STILL missing after retrieval returned `no_new_evidence=True`
        -> `(None, ["Table <N>", ...])` so Summarizer/Fact-Checker can report unverified evidence cleanly.
    """
    if not allow_handoff or state.get("enable_reader_handoff") is False:
        return None, []

    query = str(state.get("resolved_query") or state.get("query") or "").strip()
    if not query:
        return None, []

    prior_units = [u for u in (state.get("source_units") or []) if isinstance(u, dict)]
    combined_units = [*(source_units or []), *prior_units]
    if not combined_units:
        return None, []

    referenced = extract_referenced_table_ids(query, combined_units)
    if not referenced:
        return None, []

    missing_entries: list[tuple[str, list[str]]] = []
    for tid in referenced:
        complete, missing_parts = inspect_table_completeness(combined_units, tid, query=query)
        if not complete:
            missing_entries.append((tid, missing_parts))
    if not missing_entries:
        return None, []

    unresolved_labels = [
        f"Table {tid} (missing: {', '.join(parts)})" if parts else f"Table {tid}"
        for tid, parts in missing_entries
    ]
    if state.get("no_new_evidence"):
        return None, unresolved_labels

    primary_tid, primary_missing = missing_entries[0]
    retry_count = int(state.get("retry_count") or 0)
    hint_terms = list(dict.fromkeys([*primary_missing, *sorted(_content_tokens(query))[:5]]))[:6]
    query_hint = " ".join(hint_terms).strip()
    focused_queries = [f"Table {primary_tid} Bảng {primary_tid}"]
    if query_hint:
        focused_queries.append(f"Table {primary_tid} {query_hint}")

    primary_ref_pat = re.compile(rf"\b(?:table|tab\.?|bảng|bang)\s*{re.escape(primary_tid)}\b", re.IGNORECASE)
    evidence_refs: list[str] = []
    for unit in combined_units:
        uid = str(unit.get("id") or "").strip()
        if not uid or uid in evidence_refs:
            continue
        u_txt = str(unit.get("text") or unit.get("content") or "")
        if primary_ref_pat.search(u_txt):
            evidence_refs.append(uid)
        if len(evidence_refs) >= 6:
            break
    if not evidence_refs:
        for unit in combined_units[:4]:
            uid = str(unit.get("id") or "").strip()
            if uid and uid not in evidence_refs:
                evidence_refs.append(uid)

    reason = (
        f"Referenced Table {primary_tid} lacks required cells ({', '.join(primary_missing)}) in currently read evidence"
        if primary_missing
        else f"Referenced Table {primary_tid} is not present in currently read evidence"
    )
    decision = AgentDecision(
        source_agent="reader",
        status="needs_followup",
        action="request_more_evidence",
        target_agent="retrieval",
        reason=reason,
        evidence_refs=evidence_refs,
        suggested_queries=focused_queries,
        focus=[f"Table {primary_tid}", *(focused_queries[1:2])],
        round_index=retry_count,
    )
    return decision, []
