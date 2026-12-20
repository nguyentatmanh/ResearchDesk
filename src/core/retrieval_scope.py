"""
Canonical RetrievalScope contract enforced end-to-end across all 6 execution modes,
parallel branch merges, seen_chunks deduplication, structural/math rescue, and checkpoints.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, Field, field_validator

from core.document_identity import canonical_path


def canonical_chunk_doc_key(chunk: Mapping[str, Any]) -> str:
    """
    Build a collision-free document identity key for a chunk or source unit.
    Priority:
      1. `document_sha256` (separates identically named PDFs with different contents)
      2. canonical `source_path`
      3. non-empty `doc_id`
      4. unique fallback key so two chunks missing doc identity are NEVER conflated.
    """
    if not isinstance(chunk, Mapping):
        return f"__unknown_doc__:{id(chunk)}"
    sha = str(chunk.get("document_sha256") or "").strip().lower()
    if sha:
        return f"sha256:{sha}"
    src = str(chunk.get("source_path") or "").strip()
    if src:
        cpath = canonical_path(src)
        if cpath:
            return f"path:{cpath}"
    doc_id = str(chunk.get("doc_id") or "").strip()
    if doc_id and doc_id.lower() not in {"unknown", "none", "null"}:
        return f"doc:{doc_id}"
    cid = str(chunk.get("id") or chunk.get("chunk_id") or chunk.get("unit_id") or id(chunk))
    return f"__unknown_doc__:{cid}"


def _chunk_page_no(chunk: Mapping[str, Any]) -> int | None:
    raw = chunk.get("page_no")
    if raw is None:
        raw = chunk.get("page")
    if isinstance(raw, bool):
        return None
    try:
        val = int(raw)
        return val if val >= 1 else None
    except (TypeError, ValueError):
        return None


def _is_ocr_failed_chunk(chunk: Mapping[str, Any]) -> bool:
    if not isinstance(chunk, Mapping):
        return True
    if bool(chunk.get("ocr_failed")):
        return True
    meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), Mapping) else {}
    if bool(meta.get("ocr_failed")):
        return True
    txt = str(chunk.get("text") or chunk.get("content") or "").strip()
    if not txt:
        return True
    low = txt.lower()
    if (
        str(chunk.get("unit_type") or "").lower() == "ocr_scan"
        and any(marker in low for marker in ("ocr failed", "ocr_failed", "unreadable scan", "không thể đọc ocr"))
    ):
        return True
    return False


def _query_fingerprint(query: str) -> str:
    norm = " ".join(str(query or "").strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _probe_pdf_page_counts(pdf_paths: Iterable[str | None]) -> dict[str, int]:
    """Return physical PDF page counts keyed by canonical path (and sha256 if available)."""
    counts: dict[str, int] = {}
    for raw_p in pdf_paths or ():
        if not raw_p or not isinstance(raw_p, str):
            continue
        if not raw_p.lower().endswith(".pdf") or not os.path.isfile(raw_p):
            continue
        try:
            import fitz

            with fitz.open(raw_p) as doc:
                pc = int(len(doc))
            cpath = canonical_path(raw_p)
            if cpath:
                counts[f"path:{cpath}"] = pc
            try:
                from core.pdf_ingest import compute_file_sha256

                sha = compute_file_sha256(raw_p).strip().lower()
                if sha:
                    counts[f"sha256:{sha}"] = pc
            except Exception:
                pass
        except Exception:
            continue
    return counts


class RetrievalScope(BaseModel):
    """Serializable, deterministic retrieval boundary enforced across all 6 modes & checkpoints."""

    document_ids: set[str] = Field(default_factory=set)
    document_hashes: set[str] = Field(default_factory=set)
    allowed_pages: dict[str, set[int]] = Field(default_factory=dict)
    requested_pages: list[int] = Field(default_factory=list)
    strict_page_scope: bool = False
    allow_adjacent_pages: bool = False
    allow_cross_document: bool = True
    scope_valid: bool = True
    scope_error_code: str = ""  # "" | "page_out_of_range" | "page_ocr_failed" | "document_missing"
    scope_error_message: str = ""
    query_fingerprint: str = ""

    @field_validator("document_ids", "document_hashes", mode="before")
    @classmethod
    def _coerce_str_set(cls, v: Any) -> set[str]:
        if v is None:
            return set()
        if isinstance(v, str):
            cleaned = v.strip()
            if cleaned.startswith("{") and cleaned.endswith("}"):
                inner = cleaned[1:-1].strip()
                return {part.strip().strip("'\"") for part in inner.split(",") if part.strip().strip("'\"")}
            return {cleaned} if cleaned else set()
        if isinstance(v, (list, tuple, set, frozenset)):
            return {str(item).strip() for item in v if str(item).strip()}
        return set()

    @field_validator("allowed_pages", mode="before")
    @classmethod
    def _coerce_allowed_pages(cls, v: Any) -> dict[str, set[int]]:
        if not isinstance(v, Mapping):
            return {}
        out: dict[str, set[int]] = {}
        for k, raw_pages in v.items():
            key = str(k).strip()
            if not key:
                continue
            pages: set[int] = set()
            if isinstance(raw_pages, str):
                for tok in re.findall(r"\d+", raw_pages):
                    val = int(tok)
                    if val >= 1:
                        pages.add(val)
            elif isinstance(raw_pages, (list, tuple, set, frozenset)):
                for item in raw_pages:
                    if isinstance(item, bool):
                        continue
                    try:
                        val = int(item)
                        if val >= 1:
                            pages.add(val)
                    except (TypeError, ValueError):
                        continue
            out[key] = pages
        return out

    @field_validator("requested_pages", mode="before")
    @classmethod
    def _coerce_requested_pages(cls, v: Any) -> list[int]:
        if not v:
            return []
        out: list[int] = []
        for item in v:
            if isinstance(item, bool):
                continue
            try:
                val = int(item)
                if val >= 1 and val not in out:
                    out.append(val)
            except (TypeError, ValueError):
                continue
        return sorted(out)

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize strictly via JSON-mode with sorted lists so checkpoints & fingerprints are stable."""
        raw = self.model_dump(mode="json")
        raw["document_ids"] = sorted(self.document_ids)
        raw["document_hashes"] = sorted(self.document_hashes)
        raw["requested_pages"] = sorted(set(self.requested_pages))
        raw["allowed_pages"] = {
            k: sorted(v) for k, v in sorted(self.allowed_pages.items(), key=lambda kv: kv[0])
        }
        return raw

    @classmethod
    def from_state(cls, raw: Any) -> "RetrievalScope | None":
        if raw is None:
            return None
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, Mapping):
            try:
                return cls.model_validate(dict(raw))
            except Exception:
                return None
        return None

    def expected_answer_status(self) -> str | None:
        if self.scope_valid:
            return None
        if self.scope_error_code == "page_ocr_failed":
            return "INSUFFICIENT_EVIDENCE"
        return "NOT_FOUND_IN_DOCUMENT"

    def format_user_message(self, *, language: str = "vi") -> str:
        """Render a specific, localized user-facing explanation when `scope_valid` is False."""
        lang = str(language or "").strip().lower()
        is_en = lang.startswith("en")
        pages_str = ", ".join(str(p) for p in sorted(set(self.requested_pages)))
        code = str(self.scope_error_code or "").strip().lower()
        if code == "page_ocr_failed":
            if is_en:
                target = f"Page {pages_str}" if pages_str else "The requested page"
                return (
                    f"{target} exists in the selected document, but no readable text could be extracted "
                    f"(blank page or OCR failure). Insufficient evidence to answer from this page."
                )
            target_vi = f"Trang {pages_str}" if pages_str else "Trang được yêu cầu"
            return (
                f"{target_vi} tồn tại trong tài liệu đã chọn nhưng không trích xuất được văn bản "
                f"(trang trống hoặc lỗi OCR/ảnh scan mờ), nên không đủ bằng chứng để kết luận."
            )
        if code == "page_out_of_range":
            max_pg_match = re.search(r"(\d+)\s*trang", str(self.scope_error_message or ""))
            max_pg = max_pg_match.group(1) if max_pg_match else ""
            if is_en:
                target = f"Page {pages_str}" if pages_str else "The requested page"
                suffix = f" (maximum {max_pg} pages)" if max_pg else ""
                return f"{target} does not exist in the selected document{suffix}."
            target_vi = f"Trang {pages_str}" if pages_str else "Trang được yêu cầu"
            suffix_vi = f" (tối đa {max_pg} trang)" if max_pg else ""
            return f"{target_vi} không tồn tại trong tài liệu đã chọn{suffix_vi}."
        if code == "disjoint_document_scope":
            if is_en:
                return "The requested document scope has no overlap with the selected documents."
            return "Phạm vi tài liệu được yêu cầu không trùng khớp với các tài liệu đã chọn."
        if self.scope_error_message:
            return self.scope_error_message
        return (
            "The requested scope is unavailable in the selected documents."
            if is_en
            else "Phạm vi truy vấn được yêu cầu không tồn tại trong các tài liệu đã chọn."
        )

    def matches(self, chunk: Mapping[str, Any]) -> bool:
        """Return True iff `chunk` strictly satisfies this RetrievalScope."""
        if not isinstance(chunk, Mapping):
            return False
        if not self.scope_valid:
            return False

        raw_sha = str(chunk.get("document_sha256") or "").strip().lower()
        sha = "" if raw_sha in {"unknown", "none", "null"} else raw_sha
        raw_doc_id = str(chunk.get("doc_id") or "").strip()
        doc_id = "" if raw_doc_id.lower() in {"unknown", "none", "null"} else raw_doc_id
        doc_key = canonical_chunk_doc_key(chunk)

        if self.document_hashes:
            if sha:
                if sha not in self.document_hashes:
                    return False
            else:
                # Missing SHA cannot bypass a SHA-scoped boundary unless this scope also explicitly
                # authorizes `document_ids` and `doc_id` matches one of them.
                if not (self.document_ids and doc_id and doc_id in self.document_ids):
                    return False
        elif self.document_ids:
            if not doc_id or doc_id not in self.document_ids:
                return False

        if self.strict_page_scope:
            pno = _chunk_page_no(chunk)
            if pno is None:
                return False
            if not self.allowed_pages:
                return False

            allowed_for_doc: set[int] | None = None
            if doc_key in self.allowed_pages:
                allowed_for_doc = self.allowed_pages[doc_key]
            elif sha and f"sha256:{sha}" in self.allowed_pages:
                allowed_for_doc = self.allowed_pages[f"sha256:{sha}"]
            elif doc_id and f"doc:{doc_id}" in self.allowed_pages:
                allowed_for_doc = self.allowed_pages[f"doc:{doc_id}"]
            elif doc_id and doc_id in self.allowed_pages:
                allowed_for_doc = self.allowed_pages[doc_id]
            elif "*" in self.allowed_pages and not doc_key.startswith("__unknown_doc__:"):
                allowed_for_doc = self.allowed_pages["*"]

            if not allowed_for_doc:
                return False
            if pno in allowed_for_doc:
                return True
            if self.allow_adjacent_pages and (pno - 1) in allowed_for_doc:
                return True
            return False

        return True

    def filter_chunks(self, chunks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.scope_valid:
            return []
        return [c for c in chunks if isinstance(c, Mapping) and self.matches(c)]

    def narrow(self, child: "RetrievalScope") -> "RetrievalScope":
        """Intersect `self` with a stricter child scope (branches may narrow, NEVER widen)."""
        if not self.scope_valid:
            return self
        if not child.scope_valid:
            return child

        has_both_hashes = bool(self.document_hashes and child.document_hashes)
        common_hashes = (self.document_hashes & child.document_hashes) if has_both_hashes else set()
        disjoint_hashes = bool(has_both_hashes and not common_hashes)
        disjoint_ids = bool(
            not common_hashes
            and self.document_ids
            and child.document_ids
            and not (self.document_ids & child.document_ids)
        )
        if disjoint_ids or disjoint_hashes:
            return RetrievalScope(
                document_ids=set(),
                document_hashes=set(),
                allowed_pages={},
                requested_pages=sorted(set(self.requested_pages) | set(child.requested_pages)),
                strict_page_scope=self.strict_page_scope or child.strict_page_scope,
                allow_adjacent_pages=False,
                allow_cross_document=False,
                scope_valid=False,
                scope_error_code="disjoint_document_scope",
                scope_error_message="Phạm vi tài liệu giao nhau rỗng (không có tài liệu chung).",
                query_fingerprint=self.query_fingerprint or child.query_fingerprint,
            )

        if self.document_hashes and not self.document_ids:
            # A hash-only parent never delegates permission to identify a chunk by ID alone.
            doc_ids = set()
        elif self.document_ids and child.document_ids:
            inter_ids = self.document_ids & child.document_ids
            doc_ids = inter_ids if inter_ids else self.document_ids
        else:
            doc_ids = self.document_ids or child.document_ids
        doc_hashes = (
            (self.document_hashes & child.document_hashes)
            if (self.document_hashes and child.document_hashes)
            else (self.document_hashes or child.document_hashes)
        )
        strict = self.strict_page_scope or child.strict_page_scope
        merged_pages: dict[str, set[int]] = {}
        if self.strict_page_scope and child.strict_page_scope:
            for k in set(self.allowed_pages) & set(child.allowed_pages):
                inter = self.allowed_pages[k] & child.allowed_pages[k]
                if inter:
                    merged_pages[k] = inter
        elif self.strict_page_scope:
            merged_pages = {k: set(v) for k, v in self.allowed_pages.items()}
        elif child.strict_page_scope:
            merged_pages = {k: set(v) for k, v in child.allowed_pages.items()}

        valid = bool(merged_pages) if strict else True
        return RetrievalScope(
            document_ids=set(doc_ids),
            document_hashes=set(doc_hashes),
            allowed_pages=merged_pages,
            requested_pages=sorted(set(self.requested_pages) | set(child.requested_pages)),
            strict_page_scope=strict,
            allow_adjacent_pages=self.allow_adjacent_pages and child.allow_adjacent_pages,
            allow_cross_document=self.allow_cross_document and child.allow_cross_document,
            scope_valid=valid,
            scope_error_code="" if valid else "page_out_of_range",
            scope_error_message="" if valid else "Narrowed scope has no matching pages.",
            query_fingerprint=self.query_fingerprint or child.query_fingerprint,
        )


def is_invalid_retrieval_scope(state: Mapping[str, Any] | None) -> bool:
    """Return True when state carries an explicitly invalid RetrievalScope (e.g. Page 99 / OCR failed)."""
    if not isinstance(state, Mapping):
        return False
    scope = RetrievalScope.from_state(state.get("retrieval_scope"))
    return bool(scope is not None and not scope.scope_valid)


def _add_doc_identifier_variants(target: set[str], raw_val: Any) -> None:
    val = str(raw_val or "").strip()
    if not val or val.lower() in {"unknown", "none", "null"}:
        return
    target.add(val)
    base = os.path.basename(val)
    if base and base.lower() not in {"unknown", "none", "null"}:
        target.add(base)
        stem, ext = os.path.splitext(base)
        if ext.lower() == ".pdf" and stem:
            target.add(stem)


def build_root_retrieval_scope_from_state(
    state: Mapping[str, Any],
    *,
    doc_scope: Iterable[Any] = (),
    query: str = "",
) -> RetrievalScope | None:
    """
    Initialize the authoritative turn-start document boundary for Supervisor when `state`
    provides an explicit `retrieval_scope` or explicit `document_scope` Mappings, without
    prematurely rejecting mock unit-test runners that pass bare `pdf_paths` without `document_scope`.
    """
    existing = RetrievalScope.from_state(state.get("retrieval_scope"))
    if existing is not None:
        return existing

    raw_state_doc_scope = list(state.get("document_scope") or [])
    mapping_entries = [item for item in raw_state_doc_scope if isinstance(item, Mapping)]
    if not mapping_entries:
        return None

    doc_ids: set[str] = set()
    doc_hashes: set[str] = set()
    raw_paths: list[str] = []

    for item in mapping_entries:
        sha = str(item.get("document_sha256") or item.get("sha256") or "").strip().lower()
        if sha and sha not in {"unknown", "none", "null"}:
            doc_hashes.add(sha)
        for id_key in ("doc_id", "id", "name", "filename", "source_filename"):
            _add_doc_identifier_variants(doc_ids, item.get(id_key))
        p = str(item.get("path") or item.get("source_path") or "").strip()
        if p:
            raw_paths.append(p)
            _add_doc_identifier_variants(doc_ids, os.path.basename(p))
            if sha and len(sha) >= 8:
                stem, _ = os.path.splitext(os.path.basename(p))
                if stem:
                    doc_ids.add(f"{stem}__{sha[:8]}")

    for p in dict.fromkeys(raw_paths):
        if os.path.isfile(p):
            try:
                from core.pdf_ingest import compute_file_sha256

                sha = compute_file_sha256(p).strip().lower()
                if sha:
                    doc_hashes.add(sha)
                    stem, _ = os.path.splitext(os.path.basename(p))
                    if stem and len(sha) >= 8:
                        doc_ids.add(f"{stem}__{sha[:8]}")
            except Exception:
                pass

    if not doc_hashes and not doc_ids:
        return None

    return RetrievalScope(
        document_ids=doc_ids,
        document_hashes=doc_hashes,
        allowed_pages={},
        requested_pages=[],
        strict_page_scope=False,
        allow_adjacent_pages=False,
        allow_cross_document=len(doc_hashes or doc_ids) > 1,
        scope_valid=True,
        query_fingerprint=_query_fingerprint(query) if query else "",
    )


def expand_scope_for_scout_documents(
    existing_scope: Any,
    *,
    new_paths: Iterable[str | None] = (),
    new_documents: Iterable[Any] = (),
) -> dict[str, Any] | None:
    """
    Authorized Supervisor/Scout expansion of `RetrievalScope` when Literature Scout
    discovers and ingests additional documents mid-run.
    """
    prior = RetrievalScope.from_state(existing_scope)
    if prior is None:
        return None
    doc_ids = set(prior.document_ids)
    doc_hashes = set(prior.document_hashes)
    paths_to_hash: list[str] = []

    for p in (new_paths or ()):
        if isinstance(p, str) and p.strip():
            paths_to_hash.append(p.strip())
            _add_doc_identifier_variants(doc_ids, os.path.basename(p.strip()))

    for item in (new_documents or ()):
        if isinstance(item, Mapping):
            sha = str(item.get("document_sha256") or item.get("sha256") or "").strip().lower()
            if sha and sha not in {"unknown", "none", "null"}:
                doc_hashes.add(sha)
            for id_key in ("doc_id", "id", "name", "filename", "source_filename"):
                _add_doc_identifier_variants(doc_ids, item.get(id_key))
            p = str(item.get("path") or item.get("source_path") or "").strip()
            if p:
                paths_to_hash.append(p)
                _add_doc_identifier_variants(doc_ids, os.path.basename(p))

    for p in dict.fromkeys(paths_to_hash):
        if os.path.isfile(p):
            try:
                from core.pdf_ingest import compute_file_sha256

                sha = compute_file_sha256(p).strip().lower()
                if sha:
                    doc_hashes.add(sha)
                    stem, _ = os.path.splitext(os.path.basename(p))
                    if stem and len(sha) >= 8:
                        doc_ids.add(f"{stem}__{sha[:8]}")
            except Exception:
                pass

    return RetrievalScope(
        document_ids=doc_ids,
        document_hashes=doc_hashes,
        allowed_pages=dict(prior.allowed_pages),
        requested_pages=list(prior.requested_pages),
        strict_page_scope=prior.strict_page_scope,
        allow_adjacent_pages=prior.allow_adjacent_pages,
        allow_cross_document=True if len(doc_hashes or doc_ids) > 1 else prior.allow_cross_document,
        scope_valid=prior.scope_valid,
        scope_error_code=prior.scope_error_code,
        scope_error_message=prior.scope_error_message,
        query_fingerprint=prior.query_fingerprint,
    ).to_state_dict()


def _select_dominant_scope_error(invalid_scopes: list[RetrievalScope]) -> RetrievalScope | None:
    """
    Deterministically pick the highest-priority scope failure across parallel branches:
      1. `page_ocr_failed` (page physically exists -> INSUFFICIENT_EVIDENCE beats NOT_FOUND_IN_DOCUMENT)
      2. `page_out_of_range`
      3. `document_missing` / `disjoint_document_scope` / other
    """
    if not invalid_scopes:
        return None
    priority = {
        "page_ocr_failed": 0,
        "page_out_of_range": 1,
        "document_missing": 2,
        "disjoint_document_scope": 3,
    }
    return min(
        invalid_scopes,
        key=lambda sc: (
            priority.get(str(sc.scope_error_code or "").strip().lower(), 9),
            str(sc.scope_error_code or ""),
            str(sc.scope_error_message or ""),
        ),
    )


def merge_parallel_retrieval_scopes(
    root_scope: RetrievalScope | None,
    branch_scopes: Iterable[RetrievalScope],
) -> RetrievalScope | None:
    """
    Order-independent merge of parallel branch scopes with `root_scope` enforced strictly as an
    upper bound (branches may narrow documents/pages or mark requested pages invalid, NEVER widen
    past `root_scope` or overwrite sibling branches).
    """
    branches = [b for b in branch_scopes if isinstance(b, RetrievalScope)]
    if root_scope is not None and not root_scope.scope_valid:
        return root_scope
    if not branches:
        return root_scope

    # Clamp every branch inside `root_scope` first so no branch can escape root document/page bounds.
    bounded = [root_scope.narrow(b) if root_scope is not None else b for b in branches]

    valid_branches = [b for b in bounded if b.scope_valid]
    req_pages: set[int] = set(root_scope.requested_pages if root_scope is not None else [])
    for b in bounded:
        req_pages.update(b.requested_pages)

    # All branches invalid -> scope is INVALID; prefer `page_ocr_failed` (INSUFFICIENT_EVIDENCE) if any branch saw it.
    if not valid_branches:
        dom = _select_dominant_scope_error(bounded)
        doc_ids = set(root_scope.document_ids) if (root_scope and root_scope.document_ids) else set().union(*(b.document_ids for b in bounded))
        doc_hashes = set(root_scope.document_hashes) if (root_scope and root_scope.document_hashes) else set().union(*(b.document_hashes for b in bounded))
        return RetrievalScope(
            document_ids=doc_ids,
            document_hashes=doc_hashes,
            allowed_pages={},
            requested_pages=sorted(req_pages),
            strict_page_scope=bool((root_scope and root_scope.strict_page_scope) or any(b.strict_page_scope for b in bounded)),
            allow_adjacent_pages=False,
            allow_cross_document=False,
            scope_valid=False,
            scope_error_code=dom.scope_error_code if dom else "page_out_of_range",
            scope_error_message=dom.scope_error_message if dom else "",
            query_fingerprint=(root_scope.query_fingerprint if root_scope and root_scope.query_fingerprint else bounded[0].query_fingerprint),
        )

    # At least one valid narrowed branch -> deterministically union valid branches within `root_scope`.
    doc_ids: set[str] = set()
    doc_hashes: set[str] = set()
    allowed_pages: dict[str, set[int]] = {}
    for b in valid_branches:
        doc_ids.update(b.document_ids)
        doc_hashes.update(b.document_hashes)
        for k, pages in b.allowed_pages.items():
            allowed_pages.setdefault(k, set()).update(pages)

    if root_scope is not None:
        if root_scope.document_ids:
            doc_ids = (doc_ids & root_scope.document_ids) or set(root_scope.document_ids)
        if root_scope.document_hashes:
            doc_hashes = (doc_hashes & root_scope.document_hashes) or set(root_scope.document_hashes)

    all_strict = all(b.strict_page_scope for b in valid_branches)
    strict = bool((root_scope and root_scope.strict_page_scope) or (all_strict and bool(allowed_pages)))
    return RetrievalScope(
        document_ids=doc_ids,
        document_hashes=doc_hashes,
        allowed_pages=allowed_pages if strict else {},
        requested_pages=sorted(req_pages),
        strict_page_scope=strict,
        allow_adjacent_pages=any(b.allow_adjacent_pages for b in valid_branches),
        allow_cross_document=len(valid_branches) > 1 or any(b.allow_cross_document for b in valid_branches),
        scope_valid=True,
        scope_error_code="",
        scope_error_message="",
        query_fingerprint=(root_scope.query_fingerprint if root_scope and root_scope.query_fingerprint else valid_branches[0].query_fingerprint),
    )


def build_retrieval_scope(
    query: str,
    active_pool: list[dict[str, Any]],
    *,
    pdf_paths: Iterable[str | None] = (),
    existing_scope: Any = None,
    allow_adjacent_pages: bool = False,
) -> RetrievalScope:
    """
    Build or enforce the authoritative `RetrievalScope` for `query` over `active_pool`.
      - Enforces any pre-existing document boundary (`existing_scope.document_ids` / `document_hashes`)
        BEFORE scanning `active_pool` or resolving pages, even when `strict_page_scope=False`.
      - Detects explicit page requests (`trang 5`, `page 5`, `trang 12-13`, printed page offsets).
      - Distinguishes non-existent pages (`page_out_of_range` -> NOT_FOUND_IN_DOCUMENT) from
        physically existing pages whose OCR failed (`page_ocr_failed` -> INSUFFICIENT_EVIDENCE).
      - Preserves `existing_scope` across retries / checkpoint resumes of the same query while
        cleanly switching scopes when a follow-up turn asks for a different explicit page.
    """
    from agents.agent1_retrieval.tools.semantic_pipeline import (
        extract_explicit_page_targets,
        find_explicit_page_chunks,
    )

    q_fp = _query_fingerprint(query)
    prior = RetrievalScope.from_state(existing_scope)
    explicit_pages = extract_explicit_page_targets(query or "")

    # Respect pre-existing invalid scope immediately
    if prior is not None and not prior.scope_valid:
        if not prior.query_fingerprint or prior.query_fingerprint == q_fp or not explicit_pages:
            return prior

    # Authoritative document-level boundary from `prior` MUST always hold (even when not strict_page_scope)
    prior_doc_gate: RetrievalScope | None = None
    if prior is not None and (prior.document_ids or prior.document_hashes):
        prior_doc_gate = RetrievalScope(
            document_ids=set(prior.document_ids),
            document_hashes=set(prior.document_hashes),
            allowed_pages={},
            requested_pages=[],
            strict_page_scope=False,
            allow_adjacent_pages=True,
            allow_cross_document=prior.allow_cross_document,
            scope_valid=True,
            query_fingerprint=prior.query_fingerprint,
        )

    effective_pool = prior_doc_gate.filter_chunks(active_pool or []) if prior_doc_gate is not None else list(active_pool or [])

    # If a caller supplied an explicit document boundary and a non-empty pool, zero matching chunks => invalid scope!
    if prior_doc_gate is not None and (active_pool or []) and not effective_pool and not pdf_paths:
        return RetrievalScope(
            document_ids=set(prior_doc_gate.document_ids),
            document_hashes=set(prior_doc_gate.document_hashes),
            allowed_pages={},
            requested_pages=sorted(set(explicit_pages)),
            strict_page_scope=bool(explicit_pages),
            allow_adjacent_pages=False,
            allow_cross_document=False,
            scope_valid=False,
            scope_error_code="document_missing",
            scope_error_message="Không có tài liệu nào trong tập dữ liệu khớp phạm vi tài liệu đã chọn.",
            query_fingerprint=q_fp,
        )

    # Collect known document identities strictly from `effective_pool`
    pool_doc_ids: set[str] = set()
    pool_doc_hashes: set[str] = set()
    max_page_by_doc: dict[str, int] = {}
    usable_pages_by_doc: dict[str, set[int]] = {}
    ocr_failed_pages_by_doc: dict[str, set[int]] = {}

    for chunk in effective_pool:
        if not isinstance(chunk, Mapping):
            continue
        did = str(chunk.get("doc_id") or "").strip()
        if did and did.lower() not in {"unknown", "none", "null"}:
            pool_doc_ids.add(did)
        sha = str(chunk.get("document_sha256") or "").strip().lower()
        if sha:
            pool_doc_hashes.add(sha)
        dkey = canonical_chunk_doc_key(chunk)
        pno = _chunk_page_no(chunk)
        if pno is not None:
            max_page_by_doc[dkey] = max(max_page_by_doc.get(dkey, 0), pno)
            if _is_ocr_failed_chunk(chunk):
                ocr_failed_pages_by_doc.setdefault(dkey, set()).add(pno)
            else:
                usable_pages_by_doc.setdefault(dkey, set()).add(pno)

    pdf_page_counts = _probe_pdf_page_counts(pdf_paths)
    for k, pc in pdf_page_counts.items():
        if prior_doc_gate is not None and prior_doc_gate.document_hashes and k.startswith("sha256:"):
            if k[7:] not in prior_doc_gate.document_hashes:
                continue
        max_page_by_doc[k] = max(max_page_by_doc.get(k, 0), pc)

    # If retrying / resuming the SAME query and a valid prior strict scope exists, preserve it!
    if (
        prior is not None
        and prior.strict_page_scope
        and (not explicit_pages or set(explicit_pages) == set(prior.requested_pages))
        and (not prior.query_fingerprint or prior.query_fingerprint == q_fp)
    ):
        return prior

    # No explicit page target in this query -> document-level scope strictly bounded by `prior_doc_gate`
    if not explicit_pages:
        allow_learned_ids = prior_doc_gate is None or bool(prior_doc_gate.document_ids) or not bool(prior_doc_gate.document_hashes)
        fresh = RetrievalScope(
            document_ids=(pool_doc_ids if allow_learned_ids else set()) or (set(prior_doc_gate.document_ids) if prior_doc_gate else set()),
            document_hashes=pool_doc_hashes or (set(prior_doc_gate.document_hashes) if prior_doc_gate else set()),
            allowed_pages={},
            requested_pages=[],
            strict_page_scope=False,
            allow_adjacent_pages=allow_adjacent_pages,
            allow_cross_document=True,
            scope_valid=True,
            query_fingerprint=q_fp,
        )
        if prior is not None and prior.strict_page_scope and prior.query_fingerprint == q_fp:
            return prior.narrow(fresh)
        if prior_doc_gate is not None:
            return prior_doc_gate.narrow(fresh)
        return fresh

    # Explicit page target(s) present -> resolve strictly against `effective_pool` (including printed-page offsets)
    matched = (
        find_explicit_page_chunks(
            effective_pool,
            explicit_pages,
            query,
            max_chunks=max(len(effective_pool), 32),
        )
        if effective_pool
        else []
    )
    usable_matched = [c for c in matched if not _is_ocr_failed_chunk(c)]

    if usable_matched:
        allowed_pages: dict[str, set[int]] = {}
        matched_doc_ids: set[str] = set()
        matched_doc_hashes: set[str] = set()
        for c in usable_matched:
            dkey = canonical_chunk_doc_key(c)
            pno = _chunk_page_no(c)
            if pno is not None:
                allowed_pages.setdefault(dkey, set()).add(pno)
            did = str(c.get("doc_id") or "").strip()
            if did and did.lower() not in {"unknown", "none", "null"}:
                matched_doc_ids.add(did)
            sha = str(c.get("document_sha256") or "").strip().lower()
            if sha:
                matched_doc_hashes.add(sha)

        built = RetrievalScope(
            document_ids=matched_doc_ids or pool_doc_ids,
            document_hashes=matched_doc_hashes or pool_doc_hashes,
            allowed_pages=allowed_pages,
            requested_pages=sorted(set(explicit_pages)),
            strict_page_scope=True,
            allow_adjacent_pages=allow_adjacent_pages,
            allow_cross_document=len(allowed_pages) > 1,
            scope_valid=True,
            query_fingerprint=q_fp,
        )
        if prior is not None and prior.strict_page_scope and prior.query_fingerprint == q_fp:
            return prior.narrow(built)
        if prior_doc_gate is not None:
            return prior_doc_gate.narrow(built)
        return built

    # Zero usable chunks matched the requested page(s): distinguish physical OCR failure vs page out-of-range!
    overall_max_page = max(max_page_by_doc.values(), default=0)
    any_page_physically_exists = any(
        1 <= p <= overall_max_page for p in explicit_pages
    ) or any(
        p in failed_set for failed_set in ocr_failed_pages_by_doc.values() for p in explicit_pages
    )
    pages_str = ", ".join(str(p) for p in sorted(set(explicit_pages)))
    if any_page_physically_exists:
        return RetrievalScope(
            document_ids=pool_doc_ids,
            document_hashes=pool_doc_hashes,
            allowed_pages={},
            requested_pages=sorted(set(explicit_pages)),
            strict_page_scope=True,
            allow_adjacent_pages=False,
            allow_cross_document=False,
            scope_valid=False,
            scope_error_code="page_ocr_failed",
            scope_error_message=(
                f"Trang {pages_str} tồn tại trong tài liệu nhưng không trích xuất được văn bản (lỗi OCR/ảnh scan mờ)."
            ),
            query_fingerprint=q_fp,
        )
    return RetrievalScope(
        document_ids=pool_doc_ids,
        document_hashes=pool_doc_hashes,
        allowed_pages={},
        requested_pages=sorted(set(explicit_pages)),
        strict_page_scope=True,
        allow_adjacent_pages=False,
        allow_cross_document=False,
        scope_valid=False,
        scope_error_code="page_out_of_range",
        scope_error_message=(
            f"Trang {pages_str} không tồn tại trong tài liệu đã chọn (tối đa {overall_max_page} trang)."
        ),
        query_fingerprint=q_fp,
    )
