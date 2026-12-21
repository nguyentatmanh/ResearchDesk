"""
PR-07 Task-Aware Per-Agent Memory Retriever, Advisory Application, & Verified Lifecycle Helpers.

Provides ONE uniform integration layer shared across:
  - `graph.py` (`pipeline`, `hub`, and `hybrid_p2p` orchestration modes)
  - `agent_executor.py` (parallel task batches)
  - `FactCheckerAgent` (direct standalone invocations)

Security & Scientific Invariants:
  1. Strictly gated behind `AGENT_MEMORY_ENABLED` (default `False`).
  2. Strictly tenant- and workspace-isolated via explicit `(owner_id, workspace_id)` preserved
     across `AgentState`, checkpoints, and parallel task inputs.
  3. Active document scope comes ONLY from authoritative user selection (`document_scope`,
     `retrieval_scope.document_hashes`, `pdf_paths`) — NEVER polluted by stale `seen_chunks`.
  4. Semantic factual writes strictly trace every `evidence_id` to a real `EvidenceSpan` AND
     backing `SourceUnit` inside the active document scope with matching `context_hash` and
     verbatim quote containment — never fabricating hashes or bypassing verification.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from core.agent_memory import AGENT_MEMORY_POLICY, AgentMemory
from core.citation_audit import audit_claim_citations, claim_text, published_claim_id
from core.config import get_run_settings
from core.memory_store import AgentMemoryStore, get_memory_store
from core.schemas import VerificationStatus, normalize_verification_status
from core.state import compute_context_hash


def _tokenize(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z0-9À-ỹ_]{3,}", str(text or ""))}


def _extract_metric_tokens(text: str) -> set[str]:
    """Extract quantitative metric literals (decimals or percentages), ignoring bare integer table/page indices."""
    return {
        m.group(0).replace(",", ".")
        for m in re.finditer(r"\b\d+[.,]\d+%?|\b\d+%", str(text or ""))
    }


_METRIC_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("accuracy", re.compile(r"\b(?:accuracy|acc|top-?1|top-?5|độ chính xác)\b", re.IGNORECASE)),
    ("recall", re.compile(r"\b(?:recall(?:@\d+)?|sensitivity|tpr)\b", re.IGNORECASE)),
    ("precision", re.compile(r"\b(?:precision(?:@\d+)?|ppv)\b", re.IGNORECASE)),
    ("f1", re.compile(r"\b(?:f1(?:[- ]?score)?|macro[- ]?f1|micro[- ]?f1)\b", re.IGNORECASE)),
    ("efficiency", re.compile(r"\b(?:efficiency|hiệu suất)\b", re.IGNORECASE)),
    ("ece", re.compile(r"\b(?:ece|expected calibration error)\b", re.IGNORECASE)),
    ("brier", re.compile(r"\b(?:brier)\b", re.IGNORECASE)),
    ("loss", re.compile(r"\b(?:loss|perplexity|ppl)\b", re.IGNORECASE)),
    ("latency", re.compile(r"\b(?:latency|runtime|throughput|độ trễ)\b", re.IGNORECASE)),
    ("ndcg", re.compile(r"\b(?:ndcg(?:@\d+)?|mrr|map)\b", re.IGNORECASE)),
    ("auc", re.compile(r"\b(?:auroc|auprc|auc|roc)\b", re.IGNORECASE)),
    ("bleu_rouge", re.compile(r"\b(?:bleu|rouge|meteor|anls)\b", re.IGNORECASE)),
)

_ANCHOR_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "was", "were", "are", "not",
    "test", "validation", "val", "train", "dev", "split", "set", "model", "different",
    "achieved", "reached", "reported", "reports", "belongs", "rather", "than", "indoor",
    "outdoor", "field", "score", "value", "metric", "result", "results", "accuracy",
    "recall", "precision", "efficiency", "latency", "loss", "other", "another",
})


def _extract_metric_families(text: str) -> set[str]:
    low = str(text or "")
    return {fam for fam, pat in _METRIC_FAMILIES if pat.search(low)}


def _extract_subject_anchors(text: str) -> set[str]:
    """Extract table/figure identifiers (`table 3`, `table 1`) and domain entity nouns."""
    low = str(text or "").lower()
    anchors: set[str] = set()
    for m in re.finditer(r"\b(?:table|tab\.?|bảng|figure|fig\.?|hình)\s*[a-z]?\d+\b", low):
        anchors.add(re.sub(r"\s+", " ", m.group(0)).replace("tab.", "table").replace("fig.", "figure"))
    for tok in re.findall(r"[a-z][a-z0-9_-]{3,}", low):
        if tok not in _ANCHOR_STOPWORDS:
            anchors.add(tok)
    return anchors


def collect_active_document_hashes(state: Mapping[str, Any]) -> list[str]:
    """
    Collect normalized SHA-256 hashes strictly from the active user-selected documents:
      1. Authoritative `document_scope` / `retrieval_scope["document_hashes"]` / `pdf_paths`
      2. Fallback to `retrieved_docs` / `source_units` ONLY when no authoritative selection exists.
    NEVER pulls stale hashes from `seen_chunks`.
    """
    selected_hashes: set[str] = set()
    for item in state.get("document_scope") or []:
        if isinstance(item, Mapping):
            h = str(item.get("sha256") or item.get("document_sha256") or "").strip().lower()
            if h:
                selected_hashes.add(h)

    r_scope = state.get("retrieval_scope")
    if isinstance(r_scope, Mapping):
        for h in r_scope.get("document_hashes") or []:
            hs = str(h or "").strip().lower()
            if hs:
                selected_hashes.add(hs)

    if not selected_hashes:
        raw_paths = list(state.get("pdf_paths") or [])
        if state.get("pdf_path"):
            raw_paths.append(state["pdf_path"])
        if raw_paths:
            try:
                from core.pdf_ingest import compute_file_sha256

                for rp in raw_paths:
                    if isinstance(rp, str) and rp.strip() and Path(rp).is_file():
                        h = compute_file_sha256(rp)
                        if h:
                            selected_hashes.add(str(h).strip().lower())
            except Exception:
                pass

    if selected_hashes:
        return sorted(selected_hashes)

    # Only if caller supplied neither document_scope, retrieval_scope, nor pdf_paths:
    fallback_hashes: set[str] = set()
    for key in ("retrieved_docs", "source_units"):
        for item in state.get(key) or []:
            if isinstance(item, Mapping):
                h = str(item.get("document_sha256") or item.get("sha256") or "").strip().lower()
                if h:
                    fallback_hashes.add(h)
    return sorted(fallback_hashes)


def retrieve_agent_memories(
    agent_id: str,
    query: str,
    *,
    owner_id: str = "shared",
    workspace_id: str = "default",
    active_document_hashes: Iterable[str] = (),
    top_k: int = 3,
    store: AgentMemoryStore | None = None,
    required_parser_version: str | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve up to `top_k` active, strictly tenant/workspace/document-scoped advisory memories for `agent_id`.
    """
    eff_owner = str(owner_id or "").strip()
    eff_ws = str(workspace_id or "").strip()
    if not eff_owner or not eff_ws:
        return []
    mem_store = store or get_memory_store()
    candidates = mem_store.query_scoped(
        agent_id=agent_id,
        owner_id=eff_owner,
        workspace_id=eff_ws,
        active_document_hashes=active_document_hashes,
        required_parser_version=required_parser_version,
        limit=max(20, top_k * 5),
    )
    if not candidates:
        return []

    q_toks = _tokenize(query)
    scored: list[tuple[float, AgentMemory]] = []
    for mem in candidates:
        c_toks = _tokenize(mem.content)
        overlap = len(q_toks & c_toks) / float(max(1, len(q_toks))) if q_toks else 0.0
        tier_bonus = 0.25 if mem.memory_tier == "semantic" else 0.0
        score = (2.0 * overlap) + (0.6 * float(mem.confidence)) + tier_bonus
        scored.append((score, mem))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "memory_id": mem.memory_id,
            "agent_id": mem.agent_id,
            "owner_id": mem.owner_id,
            "workspace_id": mem.workspace_id,
            "memory_tier": mem.memory_tier,
            "memory_type": mem.memory_type,
            "content": mem.content,
            "confidence": mem.confidence,
            "evidence_ids": list(mem.evidence_ids),
            "document_hashes": mem.normalized_document_hashes(),
            "verification_status": mem.verification_status,
            "metadata": dict(mem.metadata or {}),
            "advisory_only": True,
        }
        for _, mem in scored[:top_k]
    ]


def inject_role_memories(
    role: str,
    state: Mapping[str, Any],
    *,
    store: AgentMemoryStore | None = None,
    top_k: int = 3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Inject strictly tenant/workspace/document-scoped advisory memories into `state` for `role`
    across ALL orchestration modes (`pipeline`, `hub`, `hybrid_p2p`, and parallel batches) when
    `AGENT_MEMORY_ENABLED=True`.

    `memories_applied` counts ONLY concrete behavioral applications (e.g. retrieval query expansion),
    NEVER passive hint attachment.
    """
    out = dict(state)
    telemetry: dict[str, Any] = {
        "enabled": False,
        "role": role,
        "memories_read": 0,
        "memories_applied": 0,
        "memory_ids_read": [],
        "memory_ids_applied": [],
    }
    if role not in AGENT_MEMORY_POLICY:
        return out, telemetry
    if not bool(getattr(get_run_settings(), "AGENT_MEMORY_ENABLED", False)):
        return out, telemetry

    telemetry["enabled"] = True
    doc_hashes = collect_active_document_hashes(state)
    owner_id = str(state.get("owner_id") or "").strip() or "shared"
    workspace_id = str(state.get("workspace_id") or "").strip() or "default"
    query = str(state.get("resolved_query") or state.get("query") or "")

    memories = retrieve_agent_memories(
        role,
        query,
        owner_id=owner_id,
        workspace_id=workspace_id,
        active_document_hashes=doc_hashes,
        top_k=top_k,
        store=store,
    )
    out["agent_memories"] = memories
    schema = dict(out.get("document_schema") or {}) if isinstance(out.get("document_schema"), Mapping) else {}
    by_role = dict(schema.get("agent_memories_by_role") or {}) if isinstance(schema.get("agent_memories_by_role"), Mapping) else {}
    by_role[role] = memories
    schema["agent_memories_by_role"] = by_role
    out["document_schema"] = schema

    telemetry["memories_read"] = len(memories)
    telemetry["memory_ids_read"] = [str(m.get("memory_id") or "") for m in memories if m.get("memory_id")]

    applied_ids: list[str] = []
    if role == "retrieval" and memories:
        existing_subs = [
            q.strip() for q in (out.get("sub_queries") or []) if isinstance(q, str) and q.strip()
        ]
        for mem in memories:
            if mem.get("memory_type") in {"query_expansion", "retrieval_strategy"}:
                hint = str((mem.get("metadata") or {}).get("suggested_query") or "").strip()
                if hint and hint not in existing_subs and len(existing_subs) < 4:
                    existing_subs.append(hint)
                    applied_ids.append(str(mem.get("memory_id") or ""))
        if applied_ids:
            out["sub_queries"] = existing_subs
    elif role in {"summarizer", "writer", "reader", "scout", "supervisor"} and memories:
        # Surface advisory hints on schema without falsely claiming the agent applied them yet
        hints = [str(m.get("content") or "").strip() for m in memories if str(m.get("content") or "").strip()]
        if hints:
            schema[f"{role}_memory_hints"] = hints[:top_k]
            out["document_schema"] = schema

    telemetry["memories_applied"] = len(applied_ids)
    telemetry["memory_ids_applied"] = applied_ids
    return out, telemetry


def _detect_split_conflation_from_memory(claim_text: str, memory_content: str) -> str | None:
    """
    Detects clause-locally when a verified `split_disambiguation` / `unit_disambiguation` memory
    establishes that a specific metric value belongs to `validation` (not `test`) or `test`
    (not `validation`), and the candidate claim asserts that exact metric under the opposite split.

    Requires BOTH compatible metric family (e.g., `accuracy` memory NEVER rejects a `recall` claim)
    AND shared subject/table/entity anchor so unrelated models sharing the same number are never conflated.
    """
    c_low = str(claim_text or "").lower()
    c_nums = _extract_metric_tokens(c_low)
    if not c_nums:
        return None

    claim_says_test = bool(re.search(r"\btest\b", c_low)) and not bool(re.search(r"\b(?:validation|val)\b", c_low))
    claim_says_val = bool(re.search(r"\b(?:validation|val)\b", c_low)) and not bool(re.search(r"\btest\b", c_low))
    if not (claim_says_test or claim_says_val):
        return None

    c_fams = _extract_metric_families(c_low)
    c_anchors = _extract_subject_anchors(c_low)

    for clause in re.split(r"[;\n]+|(?<!\d)\.(?=\s|$)", str(memory_content or "")):
        m_low = clause.strip().lower()
        if not m_low:
            continue
        shared_nums = c_nums & _extract_metric_tokens(m_low)
        if not shared_nums:
            continue

        # 1. Metric family guard: if both specify a metric family, they MUST overlap (accuracy != recall!)
        m_fams = _extract_metric_families(m_low)
        if c_fams and m_fams and c_fams.isdisjoint(m_fams):
            continue

        # 2. Subject/table/entity guard: require at least one shared anchor OR identical metric family when
        #    neither side names a distinct model/entity.
        m_anchors = _extract_subject_anchors(m_low)
        shared_anchors = c_anchors & m_anchors
        if not shared_anchors:
            # If both mention explicit distinct entities/tables with zero overlap, do not conflate!
            if c_anchors or m_anchors:
                continue
            if not (c_fams and m_fams and (c_fams & m_fams)):
                continue

        mem_says_val = bool(re.search(r"\b(?:validation|val|dev)\b", m_low))
        mem_says_not_test = bool(
            re.search(r"\b(?:not|rather than|khong phai|không phải)\s+(?:the\s+)?test\b", m_low)
            or (mem_says_val and not re.search(r"\btest\s+(?:accuracy|f1|split|set|score|efficiency)\b", m_low))
        )
        if mem_says_val and mem_says_not_test and claim_says_test:
            return f"Verified memory split conflict ({sorted(shared_nums)[0]} belongs to validation split, not test split)"

        mem_says_test = bool(re.search(r"\btest\b", m_low))
        mem_says_not_val = bool(
            re.search(r"\b(?:not|rather than|khong phai|không phải)\s+(?:the\s+)?(?:validation|val)\b", m_low)
            or (mem_says_test and not re.search(r"\b(?:validation|val)\s+(?:accuracy|f1|split|set|score|efficiency)\b", m_low))
        )
        if mem_says_test and mem_says_not_val and claim_says_val:
            return f"Verified memory split conflict ({sorted(shared_nums)[0]} belongs to test split, not validation split)"

    return None


def apply_fact_checker_memories(
    state: Mapping[str, Any],
    update: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """
    Consults verified `fact_checker` semantic memories (`split_disambiguation`, `unit_disambiguation`,
    `contradiction`, `fact_disambiguation`) to catch split/unit conflations that single-pass lexical
    matching might miss. Never relaxes grounding or fabricates support.
    """
    if not bool(getattr(get_run_settings(), "AGENT_MEMORY_ENABLED", False)):
        return update, []

    memories = [
        m for m in (state.get("agent_memories") or [])
        if isinstance(m, Mapping)
        and m.get("agent_id") == "fact_checker"
        and m.get("memory_tier") == "semantic"
        and normalize_verification_status(m.get("verification_status")) == VerificationStatus.SUPPORTED
    ]
    if not memories:
        return update, []

    verified_in = list(update.get("verified_claims") or [])
    rejected_in = list(update.get("rejected_claims") or [])
    gaps_in = list(update.get("evidence_gaps") or [])
    kept_verified: list[dict[str, Any]] = []
    applied_ids: list[str] = []
    conflicts_found = 0

    for clm in verified_in:
        if not isinstance(clm, Mapping):
            kept_verified.append(clm)
            continue
        c_text = claim_text(clm)
        conflict_reason = None
        matched_mem_id = None
        for mem in memories:
            reason = _detect_split_conflation_from_memory(c_text, str(mem.get("content") or ""))
            if reason:
                conflict_reason = reason
                matched_mem_id = str(mem.get("memory_id") or "")
                break
        if conflict_reason:
            conflicts_found += 1
            if matched_mem_id and matched_mem_id not in applied_ids:
                applied_ids.append(matched_mem_id)
            downgraded = dict(clm)
            downgraded["status"] = "contradict"
            downgraded["reasoning"] = f"{downgraded.get('reasoning', '')} | {conflict_reason}".strip(" |")
            downgraded["memory_applied_id"] = matched_mem_id
            rejected_in.append(downgraded)
            gaps_in.append(
                {
                    "missing_aspect": conflict_reason,
                    "suggested_query": str(state.get("query") or c_text[:80]),
                }
            )
        else:
            kept_verified.append(dict(clm))

    if conflicts_found > 0:
        out = dict(update)
        out["verified_claims"] = kept_verified
        out["rejected_claims"] = rejected_in
        out["evidence_gaps"] = gaps_in
        out["fact_check_label"] = "contradict"
        out["verification_status"] = VerificationStatus.CONTRADICTED.value
        return out, applied_ids

    return update, applied_ids


def _validate_claim_evidence_grounding(
    ev_ids: list[str],
    *,
    span_by_id: Mapping[str, Mapping[str, Any]],
    unit_by_id: Mapping[str, Mapping[str, Any]],
    active_doc_hashes: set[str],
) -> tuple[bool, list[str], list[str]]:
    """
    Strictly verifies every `evidence_id` resolves to a REAL `EvidenceSpan` AND backing `SourceUnit`
    within `active_doc_hashes`, with valid `context_hash` and verbatim quote containment.
    Returns `(is_valid, verified_evidence_ids, verified_evidence_hashes)`.
    """
    if not ev_ids or not span_by_id or not unit_by_id or not active_doc_hashes:
        return False, [], []

    verified_eids: list[str] = []
    verified_hashes: list[str] = []

    for eid in ev_ids:
        sp = span_by_id.get(eid)
        if not isinstance(sp, Mapping):
            return False, [], []
        quote = str(sp.get("quote") or sp.get("text") or "").strip()
        uid = str(sp.get("source_unit_id") or sp.get("unit_id") or "").strip()
        sp_doc = str(sp.get("doc_id") or "").strip()
        sp_page = sp.get("page_no") if "page_no" in sp else sp.get("page")
        sp_hash = str(sp.get("context_hash") or "").strip()
        if not quote or not uid or not sp_doc or not sp_hash:
            return False, [], []
        try:
            p_int = int(sp_page)
        except (TypeError, ValueError):
            return False, [], []
        if sp_hash != compute_context_hash(quote, sp_doc, p_int):
            return False, [], []

        unit = unit_by_id.get(uid)
        if not isinstance(unit, Mapping):
            return False, [], []
        unit_text = str(unit.get("text") or "").strip()
        if not unit_text or " ".join(quote.split()) not in " ".join(unit_text.split()):
            return False, [], []
        unit_sha = str(unit.get("document_sha256") or sp.get("document_sha256") or "").strip().lower()
        if not unit_sha or unit_sha not in active_doc_hashes:
            return False, [], []

        verified_eids.append(eid)
        verified_hashes.append(sp_hash)

    return True, verified_eids, verified_hashes


def record_verified_role_memories(
    role: str,
    state: Mapping[str, Any],
    update: Mapping[str, Any],
    *,
    store: AgentMemoryStore | None = None,
) -> list[str]:
    """
    Persists strictly policy-checked memories after `role` finishes when `AGENT_MEMORY_ENABLED=True`.
    Returns the list of newly saved `memory_id`s.
    """
    if role not in AGENT_MEMORY_POLICY:
        return []
    if not bool(getattr(get_run_settings(), "AGENT_MEMORY_ENABLED", False)):
        return []

    mem_store = store or get_memory_store()
    merged = {**dict(state), **dict(update)}
    doc_hashes = collect_active_document_hashes(merged)
    active_hash_set = set(doc_hashes)
    owner_id = str(merged.get("owner_id") or "").strip() or "shared"
    workspace_id = str(merged.get("workspace_id") or "").strip() or "default"
    session_id = str(merged.get("session_id") or merged.get("run_id") or "")
    source_run_id = str(merged.get("run_id") or session_id or "local_run")
    query = str(merged.get("resolved_query") or merged.get("query") or "").strip()

    saved_ids: list[str] = []

    if role == "scout":
        scout_sources = [
            s for s in (update.get("scout_results") or merged.get("scout_results") or [])
            if isinstance(s, Mapping) and (s.get("verified") or s.get("downloaded") or s.get("path"))
        ]
        if scout_sources and query:
            s0 = scout_sources[0]
            title = str(s0.get("title") or s0.get("name") or s0.get("url") or "").strip()
            if title:
                rec = AgentMemory(
                    agent_id="scout",
                    source_agent_id="scout",
                    source_run_id=source_run_id,
                    owner_id=owner_id,
                    workspace_id=workspace_id,
                    session_id=session_id,
                    memory_tier="episodic",
                    memory_type="source_discovery",
                    document_hashes=doc_hashes,
                    content=f"Verified literature source '{title[:180]}' discovered for query '{query[:120]}'.",
                    confidence=0.85,
                    metadata={"source_title": title[:180], "search_query": query[:140]},
                )
                ok, _ = mem_store.save(rec, write_context={"source_verified": True})
                if ok:
                    saved_ids.append(rec.memory_id)

    elif role == "fact_checker":
        v_status = normalize_verification_status(
            update.get("verification_status") or update.get("fact_check_label")
        )
        if v_status != VerificationStatus.SUPPORTED or not active_hash_set:
            return saved_ids
        raw_spans = [s for s in (merged.get("evidence_spans") or []) if isinstance(s, Mapping)]
        units = [u for u in (merged.get("source_units") or []) if isinstance(u, Mapping)]
        if not raw_spans or not units:
            return saved_ids

        # Enforce unique evidence_span IDs (reject duplicate span IDs just like CitationAudit)
        span_id_counts: dict[str, int] = {}
        span_by_id: dict[str, Mapping[str, Any]] = {}
        for s in raw_spans:
            sid = str(s.get("id") or "").strip()
            if not sid:
                continue
            span_id_counts[sid] = span_id_counts.get(sid, 0) + 1
            span_by_id[sid] = s
        unit_by_id = {
            str(u.get("id") or u.get("chunk_id") or "").strip(): u
            for u in units
            if str(u.get("id") or u.get("chunk_id") or "").strip()
        }
        if not span_by_id or not unit_by_id:
            return saved_ids

        # Run the authoritative production Citation Audit at claim level BEFORE persisting any semantic memory!
        # Blocks wrong page, wrong doc, broken SourceUnit hash, wrong span SHA, duplicate span ID, and
        # hallucinated numeric/semantic drift (e.g. 99.9% when source states 91.2%).
        from core.retrieval_scope import RetrievalScope

        all_candidate_claims = [c for c in (update.get("verified_claims") or []) if isinstance(c, Mapping)]
        if not all_candidate_claims:
            return saved_ids

        # Audit the full list before applying the write limit so duplicate IDs cannot be hidden.
        audit_state = dict(merged)
        audit_state["verified_claims"] = [dict(c) for c in all_candidate_claims]
        if not audit_state.get("retrieval_scope"):
            audit_state["retrieval_scope"] = RetrievalScope(
                document_hashes=set(active_hash_set),
                strict_page_scope=False,
                scope_valid=True,
            ).to_state_dict()
        audit_res = audit_claim_citations(audit_state)
        audited_claims = audit_res.get("claims") if isinstance(audit_res, Mapping) else {}

        for pos, clm in enumerate(all_candidate_claims, start=1):
            if len(saved_ids) >= 2:
                break
            cid = published_claim_id(clm, pos)
            try:
                conf = float(clm.get("confidence", 0.0))
            except (TypeError, ValueError, OverflowError):
                continue
            c_text = claim_text(clm).strip()
            if not 0.75 <= conf <= 1.0 or not c_text:
                continue

            # Resolve exact CitationAudit verdict for this canonical `published_claim_id`
            audit_entry = audited_claims.get(cid) if isinstance(audited_claims, Mapping) else None
            if not isinstance(audit_entry, Mapping) or audit_entry.get("status") != "verified":
                continue

            raw_eids = [
                str(eid).strip() for eid in (audit_entry.get("evidence_ids") or [])
                if isinstance(eid, str) and eid.strip()
            ]
            if not raw_eids or any(span_id_counts.get(eid, 0) != 1 for eid in raw_eids):
                continue

            ev_ok, verified_eids, verified_hashes = _validate_claim_evidence_grounding(
                raw_eids,
                span_by_id=span_by_id,
                unit_by_id=unit_by_id,
                active_doc_hashes=active_hash_set,
            )
            if not ev_ok:
                continue

            # Extra defense-in-depth: confirm every span's SHA, doc_id, page_no, and unit context_hash align
            meta_aligned = True
            for eid in verified_eids:
                sp = span_by_id[eid]
                uid = str(sp.get("source_unit_id") or sp.get("unit_id") or "").strip()
                u = unit_by_id.get(uid) or {}
                sp_sha = str(sp.get("document_sha256") or "").strip().lower()
                u_sha = str(u.get("document_sha256") or "").strip().lower()
                if (sp_sha and sp_sha not in active_hash_set) or (sp_sha and u_sha and sp_sha != u_sha):
                    meta_aligned = False
                    break
                sp_doc = str(sp.get("doc_id") or "").strip()
                u_doc = str(u.get("doc_id") or "").strip()
                if u_doc and sp_doc and sp_doc != u_doc:
                    meta_aligned = False
                    break
                if sp.get("page_no") is not None and u.get("page_no") is not None:
                    try:
                        if int(sp["page_no"]) != int(u["page_no"]):
                            meta_aligned = False
                            break
                    except (TypeError, ValueError):
                        meta_aligned = False
                        break
            if not meta_aligned:
                continue

            mem_type = (
                "split_disambiguation"
                if re.search(r"\b(?:validation|val|test|train|split)\b", c_text, re.IGNORECASE)
                else "fact_disambiguation"
            )
            rec = AgentMemory(
                agent_id="fact_checker",
                source_agent_id="fact_checker",
                source_run_id=source_run_id,
                owner_id=owner_id,
                workspace_id=workspace_id,
                session_id=session_id,
                memory_tier="semantic",
                memory_type=mem_type,
                document_hashes=doc_hashes,
                evidence_ids=verified_eids,
                evidence_hashes=verified_hashes,
                content=c_text,
                confidence=conf,
                verification_status=VerificationStatus.SUPPORTED.value,
            )
            ok, _reason = mem_store.save(
                rec,
                write_context={
                    "evidence_is_valid": True,
                    "document_scope_is_valid": True,
                    "evidence_verified": True,
                },
            )
            if ok:
                saved_ids.append(rec.memory_id)

    elif role == "retrieval":
        docs = [d for d in (update.get("retrieved_docs") or []) if isinstance(d, Mapping)]
        if docs and query:
            top_doc = docs[0]
            top_pg = top_doc.get("page_no") or top_doc.get("page") or 1
            rec = AgentMemory(
                agent_id="retrieval",
                source_agent_id="retrieval",
                source_run_id=source_run_id,
                owner_id=owner_id,
                workspace_id=workspace_id,
                session_id=session_id,
                memory_tier="episodic",
                memory_type="retrieval_strategy",
                document_hashes=doc_hashes,
                evidence_ids=[str(top_doc.get("id") or top_doc.get("chunk_id") or f"p{top_pg}")],
                content=f"Effective retrieval for '{query[:120]}' located relevant evidence on page {top_pg}.",
                confidence=0.85,
                metadata={"suggested_query": query[:140], "top_page": top_pg},
            )
            ok, _ = mem_store.save(rec, write_context={"useful_evidence": True})
            if ok:
                saved_ids.append(rec.memory_id)

    elif role == "reader":
        units = [
            u for u in (update.get("source_units") or [])
            if isinstance(u, Mapping)
            and str(u.get("unit_type") or "").lower() in {"table", "chart", "equation"}
            and float(u.get("confidence", 0.0) or 0.0) >= 0.85
        ]
        if units:
            u0 = units[0]
            rec = AgentMemory(
                agent_id="reader",
                source_agent_id="reader",
                source_run_id=source_run_id,
                owner_id=owner_id,
                workspace_id=workspace_id,
                session_id=session_id,
                memory_tier="episodic",
                memory_type="layout_note",
                document_hashes=doc_hashes,
                evidence_ids=[str(u0.get("id") or "unit_0")],
                content=f"Verified {u0.get('unit_type')} layout on page {u0.get('page_no', 1)} ({u0.get('extraction_method', 'structured')}).",
                confidence=float(u0.get("confidence", 0.88) or 0.88),
            )
            ok, _ = mem_store.save(rec, write_context={"extraction_verified": True})
            if ok:
                saved_ids.append(rec.memory_id)

    elif role == "summarizer":
        if str(update.get("critic_action") or "").lower() == "approve" and str(update.get("answer") or "").strip():
            rec = AgentMemory(
                agent_id="summarizer",
                source_agent_id="summarizer",
                source_run_id=source_run_id,
                owner_id=owner_id,
                workspace_id=workspace_id,
                session_id=session_id,
                memory_tier="episodic",
                memory_type="critic_feedback",
                document_hashes=doc_hashes,
                content=f"Synthesis approved by Critic for '{query[:120]}'.",
                confidence=0.85,
            )
            ok, _ = mem_store.save(rec, write_context={"feedback_resolved": True})
            if ok:
                saved_ids.append(rec.memory_id)

    elif role == "writer":
        if bool(merged.get("user_accepted_memory")) and str(update.get("final_report") or update.get("answer") or "").strip():
            rec = AgentMemory(
                agent_id="writer",
                source_agent_id="writer",
                source_run_id=source_run_id,
                owner_id=owner_id,
                workspace_id=workspace_id,
                session_id=session_id,
                memory_tier="episodic",
                memory_type="report_structure",
                document_hashes=doc_hashes,
                content=f"User-accepted report structure for '{query[:120]}'.",
                confidence=0.90,
            )
            ok, _ = mem_store.save(rec, write_context={"user_accepted": True})
            if ok:
                saved_ids.append(rec.memory_id)

    elif role == "supervisor":
        v_status = normalize_verification_status(merged.get("verification_status"))
        if bool(merged.get("research_completed")) and v_status == VerificationStatus.SUPPORTED:
            sup_mode = str(merged.get("supervisor_mode") or "hub")
            rec = AgentMemory(
                agent_id="supervisor",
                source_agent_id="supervisor",
                source_run_id=source_run_id,
                owner_id=owner_id,
                workspace_id=workspace_id,
                session_id=session_id,
                memory_tier="episodic",
                memory_type="orchestration_strategy",
                document_hashes=doc_hashes,
                content=f"Orchestration mode '{sup_mode}' succeeded and passed verification for intent '{merged.get('intent', 'FACTOID')}'.",
                confidence=0.90,
                verification_status=VerificationStatus.SUPPORTED.value,
                metadata={"supervisor_mode": sup_mode, "intent": merged.get("intent")},
            )
            ok, _ = mem_store.save(rec, write_context={"run_verified": True})
            if ok:
                saved_ids.append(rec.memory_id)

    return saved_ids
