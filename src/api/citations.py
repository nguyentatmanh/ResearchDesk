"""Persist audited evidence and resolve document routes in the local catalog."""

import hashlib
import os
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from core.citation_audit import citation_location, citation_source_units, evidence_quote, get_citation_audit
from core.document_identity import valid_bbox
from core.pdf_targets import is_equation_target, pdf_target_fields, region_hints
from core.state import AgentState, compute_context_hash


def _norm_path_key(raw: str | Path) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(raw))))


def file_sha256(path: Path) -> str | None:
    try:
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    except OSError:
        return None


def _document_aliases(documents: list[dict[str, Any]]) -> dict[str, set[str]]:
    aliases = defaultdict(set)
    for document in documents:
        document_id = document["id"]
        aliases[document_id].add(document_id)
        sha = str(document.get("sha256") or "").strip().lower()
        for field in ("name", "path"):
            raw = document.get(field)
            if raw:
                path = PurePosixPath(raw.replace("\\", "/"))
                for alias in {raw, path.name, path.stem}:
                    aliases[alias].add(document_id)
                if sha:
                    aliases[f"{path.stem}__{sha[:8]}"].add(document_id)
                    # Strip leading upload prefix if present to match display_title__sha8 too
                    clean_stem = path.stem
                    for pref in (f"{document_id}_",):
                        if clean_stem.startswith(pref):
                            clean_stem = clean_stem[len(pref):]
                    aliases[f"{clean_stem}__{sha[:8]}"].add(document_id)
    return aliases


def citation_references(
    trace: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    file_versions: dict[Path, str] | None = None,
) -> list[dict[str, Any]]:
    references = get_citation_audit(trace).get("references") or []
    if not references:
        return []

    aliases = _document_aliases(documents)
    docs_by_id = {document["id"]: document for document in documents}
    catalog_ids = set(docs_by_id)
    spans_by_id = {
        span["id"]: span
        for span in spans
        if isinstance(span, dict) and isinstance(span.get("id"), str)
    }
    locations = {sid: citation_location(sp) for sid, sp in spans_by_id.items()}
    resolved = []
    if file_versions is None:
        file_versions = {}
    for ref in references:
        if not isinstance(ref, dict) or type(ref.get("ref_id")) is not int or ref["ref_id"] < 1:
            continue
        loc = citation_location(ref)
        evidence_id = ref.get("evidence_id")
        if not loc or not isinstance(evidence_id, str) or locations.get(evidence_id) != loc:
            continue
        source_id, page = loc
        if "catalog_id" in ref:
            document_id = ref["catalog_id"]
        else:
            matches = aliases.get(source_id, set())
            document_id = next(iter(matches)) if len(matches) == 1 else None
        if document_id in catalog_ids:
            entry: dict[str, Any] = {
                "ref_id": ref["ref_id"],
                "document_id": document_id,
                "page": page,
                "evidence_id": evidence_id,
            }
            span_obj = spans_by_id.get(evidence_id) or {}
            version = docs_by_id[document_id].get("sha256")
            if version:
                if span_obj.get("document_sha256") not in (None, "", version):
                    continue
                entry["document_sha256"] = version
            if span_obj.get("quote"):
                entry["quote"] = span_obj["quote"]
            # The original evidence owns the occurrence, even when the audit also carries a box.
            raw = {**span_obj, "bbox": span_obj.get("bbox") or ref.get("bbox")}
            unit_id_str = str(span_obj.get("source_unit_id") or span_obj.get("unit_id") or "").strip()
            if not raw.get("figure_id") and unit_id_str.endswith(":embedded_text"):
                fig_match = re.fullmatch(r"(fig-[0-9a-f]{24}-p([1-9]\d*)-f[1-9]\d*):embedded_text", unit_id_str)
                if fig_match and int(fig_match[2]) == page:
                    raw["figure_id"] = fig_match[1]
                    raw["unit_type"] = "figure"
                    raw["extraction_method"] = raw.get("extraction_method") or "vision"
            if is_equation_target(raw) or any(raw.get(key) for key in ("bbox", "pdfjs_region", "figure_id", "normalized_bbox", "visual_bbox")):
                fields = pdf_target_fields(raw, docs_by_id[document_id], page, file_versions)
                entry.update({k: v for k, v in fields.items() if v is not None})
                for key in ("unit_type", "extraction_method", "source_unit_id"):
                    if span_obj.get(key):
                        entry[key] = span_obj[key]
            elif span_obj.get("occurrence_id"):
                entry["occurrence_id"] = span_obj["occurrence_id"]
            # The crop endpoint expects unrotated point coordinates, never normalized fractions.
            bbox = (entry.get("pdfjs_region") or {}).get("bbox")
            if bbox is not None:
                bbox_q = ",".join(str(v) for v in bbox)
                entry["crop_url"] = f"/api/documents/{document_id}/crop?page={page}&bbox={bbox_q}"
                if entry.get("document_sha256"):
                    entry["crop_url"] += f"&sha256={entry['document_sha256']}"
            resolved.append(entry)
    return resolved


def pin_citation_provenance(
    trace: list[dict[str, Any]], state: AgentState, documents: list[dict[str, Any]]
) -> None:
    """Freeze the Reader content and its run-scoped document association for audited spans."""
    audit = get_citation_audit(trace)
    if not audit:
        return
    evidence_ids = {
        eid for check in audit["claims"].values()
        if check["status"] == "verified" for eid in check["evidence_ids"]
    }
    from core.document_identity import resolve_source

    units = citation_source_units(state, evidence_ids)
    spans = {s["id"]: s for s in state.get("evidence_spans") or [] if isinstance(s, dict) and s.get("id")}
    aliases = _document_aliases(documents)
    by_id = {document["id"]: document for document in documents}
    by_path = {_norm_path_key(document["path"]): document["id"] for document in documents if document.get("path")}
    file_versions: dict[str, str | None] = {}
    provenance = {}
    for evidence_id in sorted(evidence_ids):
        entry = provenance[evidence_id] = {"status": "unresolved_source_unit"}
        unit = units.get(evidence_id)
        if unit is None:
            continue
        location = citation_location(unit)
        if not location:
            continue
        doc_id, page_no = location
        text = evidence_quote(unit)
        digest = compute_context_hash(text, doc_id, page_no)
        if unit.get("context_hash") not in (None, "", digest):
            continue
        entry["source_unit"] = {
            "id": unit["id"], "text": text, "doc_id": doc_id, "page_no": page_no,
            "context_hash": digest, "character_offset": unit.get("character_offset"),
            "bbox": unit.get("bbox"),
            "unit_type": unit.get("unit_type") or "text",
            "extraction_method": unit.get("extraction_method") or "native_text",
            "confidence": unit.get("confidence", 1.0),
        }
        path = unit.get("source_path")
        if isinstance(path, str) and path:
            source_id = by_path.get(_norm_path_key(path))
        else:
            matches = aliases.get(doc_id, set())
            if len(matches) > 1:
                entry["status"] = "ambiguous_document"
                continue
            source_id = next(iter(matches), None)
        if source_id is None:
            entry["status"] = "unresolved_document"
            continue
        document = by_id[source_id]
        span = spans.get(evidence_id) or {}
        if any(
            (obj.get("document_sha256") and obj["document_sha256"] != document.get("sha256"))
            or (obj.get("document_id") and obj["document_id"] != source_id)
            or (obj.get("doc_id") in by_id and obj["doc_id"] != source_id)
            or (obj.get("source_path") and resolve_source(obj, documents).document_id != source_id)
            for obj in (unit, span)
        ):
            entry["status"] = "source_changed"
            continue
        entry["source_unit"]["document_sha256"] = unit.get("document_sha256")
        if source_id not in file_versions:
            file_versions[source_id] = file_sha256(Path(document["path"]))
        current = file_versions[source_id]
        if current is None:
            entry["status"] = "source_unavailable"
        elif current != document["sha256"]:
            entry["status"] = "source_changed"
        else:
            entry["status"] = "linked"
            entry["document"] = {key: document[key] for key in ("id", "name", "sha256")}
    audit["evidence_provenance"] = provenance

    for ref in audit.get("references") or []:
        source = provenance.get(ref.get("evidence_id"), {}).get("document", {}).get("id")
        ref["catalog_id"] = source if source and by_id[source]["catalogued"] else None


def republish_valid_claims(trace: list[dict], state: AgentState, documents: list[dict]) -> dict | None:
    """Drop whole claims with invalid dependencies and regenerate every visible surface once."""
    from core.citation_audit import published_claim_id, write_with_citation_audit
    from modes.cpu_min.writer import CPUMinWriterAgent

    audit = get_citation_audit(trace)
    valid = {eid for eid, item in audit.get("evidence_provenance", {}).items() if item.get("status") == "linked"}
    keep, dropped = [], []
    for pos, claim in enumerate(state.get("verified_claims") or [], 1):
        cid = published_claim_id(claim, pos)
        ids = audit["claims"].get(cid, {}).get("evidence_ids") or []
        if ids and set(ids) <= valid:
            keep.append({**claim, "evidence_ids": ids})
        else:
            dropped.append({"claim_id": cid, "status": "UNVERIFIED", "reason": "source_unavailable"})
    if not keep or not dropped:
        return None
    subset = dict(state, verified_claims=keep, unverified_claims=dropped, answer="", short_answer="",
                  answer_status="PARTIAL_EVIDENCE", evidence_gaps=[{"missing_aspect": "source_unavailable"}],
                  evidence_spans=[s for s in state.get("evidence_spans") or [] if s.get("id") in valid])
    result = write_with_citation_audit(subset, CPUMinWriterAgent().run)
    result["evidence_spans"] = subset["evidence_spans"]
    pin_citation_provenance(result["reasoning_trace"], subset, documents)
    checked = get_citation_audit(result["reasoning_trace"]).get("evidence_provenance") or {}
    if not checked or any(entry["status"] != "linked" for entry in checked.values()):
        return None
    return result


def format_run_evidence(
    spans: list[Any],
    references: list[dict[str, Any]],
    documents: list[dict[str, Any]] | None = None,
    file_versions: dict[Path, str] | None = None,
) -> list[dict[str, Any]]:
    spans_by_id = {s["id"]: s for s in spans if isinstance(s, dict) and isinstance(s.get("id"), str)}
    refs_by_ev_id = {
        ref["evidence_id"]: ref
        for ref in references
        if isinstance(ref, dict) and isinstance(ref.get("evidence_id"), str)
    }
    canonical_docs = {
        citation_location(spans_by_id[ref["evidence_id"]]): ref["document_id"]
        for ref in references
        if ref.get("evidence_id") in spans_by_id
    }
    # Also map by source `doc_id` stem across pages so unreferenced sibling pages of the same
    # paper still resolve to their exact catalog `document_id` (preventing dead clicks in Sidecar).
    canonical_by_doc: dict[str, set[str]] = defaultdict(set)
    for loc_key, cat_id in canonical_docs.items():
        if loc_key and loc_key[0] and cat_id:
            canonical_by_doc[loc_key[0]].add(cat_id)
    unique_doc_catalog = {
        stem: next(iter(cat_ids))
        for stem, cat_ids in canonical_by_doc.items()
        if len(cat_ids) == 1
    }
    docs_by_id = {
        d["id"]: d for d in (documents or []) if isinstance(d, dict) and d.get("id")
    }
    aliases = _document_aliases(documents) if documents else {}
    if file_versions is None:
        file_versions = {}
    evidence = []
    for i, raw in enumerate(spans, start=1):
        span = raw if isinstance(raw, dict) else {"quote": str(raw)}
        location = citation_location(span)
        doc_id, page = location or ("", None)
        ev_id = span.get("id") or f"legacy_ev_{i}"
        matched_ref = refs_by_ev_id.get(ev_id) or {}
        resolved_doc_id = (
            matched_ref.get("document_id")
            or canonical_docs.get(location)
            or unique_doc_catalog.get(doc_id)
            or doc_id
        )
        # Resolve geometry for unreferenced spans (especially Vision equations & figures) when catalog docs are provided
        resolved_fields: dict[str, Any] = {}
        if not matched_ref and page and docs_by_id:
            doc_obj = docs_by_id.get(resolved_doc_id)
            if doc_obj is None and doc_id:
                cands = aliases.get(doc_id, set())
                if len(cands) == 1:
                    cid = next(iter(cands))
                    doc_obj = docs_by_id.get(cid)
                    if doc_obj is not None:
                        resolved_doc_id = cid
            if doc_obj is not None and (
                is_equation_target(span)
                or any(span.get(k) for k in ("bbox", "pdfjs_region", "figure_id", "normalized_bbox", "visual_bbox"))
            ):
                resolved_fields = pdf_target_fields(span, doc_obj, page, file_versions)

        geom_src = matched_ref if matched_ref else resolved_fields
        regions = region_hints(span, page) if page else []
        if isinstance(geom_src.get("pdfjs_region"), dict):
            regions = [geom_src["pdfjs_region"]]
        elif not regions:
            bbox = valid_bbox(geom_src.get("bbox") or span.get("bbox"))
            if bbox is not None:
                is_fig = bool(span.get("figure_id") or span.get("unit_type") in ("figure", "chart", "diagram"))
                box_h = bbox[3] - bbox[1]
                is_norm = max(bbox) <= 1.0
                if not ((is_norm and box_h > (0.78 if is_fig else 0.36)) or (not is_norm and box_h > (620 if is_fig else 300))):
                    regions = [{"page": page, "bbox": bbox}]
        ev_entry: dict[str, Any] = {
            "id": ev_id,
            "document_id": resolved_doc_id,
            "filename": doc_id,
            "quote": evidence_quote(span),
            "page": page,
            "start": span.get("start"),
            "end": span.get("end"),
            "relevance": "Đoạn bằng chứng do hệ thống thu thập",
            "chunk_id": span.get("source_unit_id") or span.get("unit_id") or f"legacy_ch_{i}",
            "regions": regions,
        }
        for key in ("document_sha256", "occurrence_id", "source_unit_id", "figure_id"):
            value = geom_src.get(key) or span.get(key)
            if value:
                ev_entry[key] = value
        for key in ("region_verified", "figure_box", "pdfjs_region", "bbox", "normalized_bbox", "visual_bbox"):
            if key in geom_src and geom_src[key] is not None:
                ev_entry[key] = geom_src[key]
        unit_type = span.get("unit_type") or geom_src.get("unit_type")
        if unit_type:
            ev_entry["unit_type"] = unit_type
        ext_method = span.get("extraction_method") or geom_src.get("extraction_method")
        if ext_method:
            ev_entry["extraction_method"] = ext_method
        if span.get("extraction_confidence") is not None:
            ev_entry["confidence"] = span["extraction_confidence"]
        elif span.get("confidence") is not None:
            ev_entry["confidence"] = span["confidence"]
        evidence.append(ev_entry)
    return evidence


def hydrate_trace_pdf_targets(
    traces: list[Any],
    documents: list[dict[str, Any]],
    file_versions: dict[Path, str] | None = None,
) -> list[Any]:
    """Hydrate historical trace PDF targets: attach verified equation boxes & purge stale unverified chunk boxes."""
    if not traces or not documents:
        return traces
    from core.pdf_ingest import bbox_matches_quote_on_page, compute_file_sha256

    docs_by_id = {d["id"]: d for d in documents if isinstance(d, dict) and d.get("id")}
    aliases = _document_aliases(documents)
    if file_versions is None:
        file_versions = {}

    def resolve_doc(target: dict[str, Any]) -> dict[str, Any] | None:
        for key in ("catalog_id", "document_id", "doc_id", "doc_name"):
            val = target.get(key)
            if not val:
                continue
            s = str(val).strip()
            if s in docs_by_id:
                return docs_by_id[s]
            cands = aliases.get(s, set())
            if len(cands) == 1:
                return docs_by_id.get(next(iter(cands)))
        return None

    def hydrate_one(t: Any) -> Any:
        if not isinstance(t, dict):
            return t
        page = t.get("page") or t.get("page_no")
        try:
            page_no = int(page)
        except (TypeError, ValueError):
            return t
        if page_no < 1:
            return t
        doc_obj = resolve_doc(t)
        if not doc_obj:
            return t

        if is_equation_target(t) and t.get("region_verified") is not True:
            fields = pdf_target_fields(t, doc_obj, page_no, file_versions)
            if fields.get("region_verified") is True:
                updated = dict(t)
                updated.update({k: v for k, v in fields.items() if v is not None})
                updated.setdefault("document_id", doc_obj["id"])
                updated.setdefault("catalog_id", doc_obj["id"])
                return updated
            return t

        # Purge stale or oversized unverified chunk bboxes on prose/table trace targets so they never block exact PDF.js hits
        if t.get("region_verified") is not True and t.get("bbox") and not t.get("figure_id"):
            ut = str(t.get("unit_type") or "text").strip().lower()
            if ut in ("", "text", "table"):
                box = valid_bbox(t.get("bbox"))
                quote = str(t.get("quote") or t.get("text") or "").strip()
                stale = False
                if box is None:
                    stale = True
                else:
                    h = box[3] - box[1]
                    is_norm = max(box) <= 1.0
                    if (is_norm and h > 0.36) or (not is_norm and h > 300):
                        stale = True
                    elif not is_norm and len(quote) >= 24 and doc_obj.get("path"):
                        src = Path(doc_obj["path"]).resolve()
                        if src.suffix.lower() == ".pdf" and src.is_file():
                            if src not in file_versions:
                                file_versions[src] = compute_file_sha256(src)
                            if not bbox_matches_quote_on_page(src, file_versions[src], page_no, box, quote):
                                stale = True
                if stale:
                    updated = dict(t)
                    for k in ("bbox", "normalized_bbox", "visual_bbox", "pdfjs_region", "regions"):
                        updated.pop(k, None)
                    return updated
        return t

    out = []
    for entry in traces:
        if not isinstance(entry, dict):
            out.append(entry)
            continue
        changed = False
        new_entry = entry
        snap = entry.get("live_pdf_snapshot")
        if isinstance(snap, dict) and isinstance(snap.get("targets"), list) and snap["targets"]:
            new_targets = [hydrate_one(t) for t in snap["targets"]]
            if any(a is not b for a, b in zip(new_targets, snap["targets"])):
                new_entry = dict(new_entry)
                new_entry["live_pdf_snapshot"] = {**snap, "targets": new_targets}
                changed = True
        ev_refs = entry.get("evidence_refs")
        if isinstance(ev_refs, list) and ev_refs:
            new_refs = [hydrate_one(t) for t in ev_refs]
            if any(a is not b for a, b in zip(new_refs, ev_refs)):
                if not changed:
                    new_entry = dict(new_entry)
                new_entry["evidence_refs"] = new_refs
        out.append(new_entry)
    return out
