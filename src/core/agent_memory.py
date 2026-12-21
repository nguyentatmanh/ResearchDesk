"""
PR-07 Three-Tier Per-Agent Long-Term Memory Contract & Write-Gate Policy.

Distinguishes:
  1. Working Memory: single-run `AgentState` / `EvidenceStore` / `seen_chunks` (in-flight).
  2. Episodic Memory (`memory_tier="episodic"`): cross-session operational lessons
     (effective queries, Critic feedback, report styles, Supervisor orchestration patterns).
  3. Semantic Memory (`memory_tier="semantic"`): strictly verified factual disambiguations
     pinned to exact `document_hashes`, `evidence_hashes`, `parser_version`, and
     canonical `VerificationStatus.SUPPORTED`.

NOTE: Long-term memory is advisory symbolic context persisted in SQLite — it does NOT
alter model weights or bypass verbatim `EvidenceSpan` grounding / Citation Audit.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field

from core.pdf_ingest import parser_version as current_parser_version
from core.schemas import VerificationStatus, normalize_verification_status


AgentMemoryOwner = Literal[
    "scout",
    "retrieval",
    "reader",
    "summarizer",
    "fact_checker",
    "writer",
    "supervisor",
]
MemoryTier = Literal["episodic", "semantic"]


# Explicit per-agent write permissions (memory_types and permitted tiers)
AGENT_MEMORY_POLICY: dict[str, dict[str, Any]] = {
    "scout": {
        "tiers": frozenset({"episodic"}),
        "types": frozenset({"source_discovery", "search_query"}),
        "required_flag": "source_verified",
    },
    "retrieval": {
        "tiers": frozenset({"episodic"}),
        "types": frozenset({"query_expansion", "retrieval_strategy"}),
        "required_flag": "useful_evidence",
    },
    "reader": {
        "tiers": frozenset({"episodic", "semantic"}),
        "types": frozenset({"layout_note", "table_structure", "equation_note"}),
        "required_flag": "extraction_verified",
    },
    "summarizer": {
        "tiers": frozenset({"episodic"}),
        "types": frozenset({"synthesis_error", "critic_feedback"}),
        "required_flag": "feedback_resolved",
    },
    "fact_checker": {
        "tiers": frozenset({"semantic", "episodic"}),
        "types": frozenset({"contradiction", "unit_disambiguation", "split_disambiguation", "fact_disambiguation"}),
        "required_flag": "evidence_verified",
    },
    "writer": {
        "tiers": frozenset({"episodic"}),
        "types": frozenset({"report_style", "report_structure"}),
        "required_flag": "user_accepted",
    },
    "supervisor": {
        "tiers": frozenset({"episodic"}),
        "types": frozenset({"orchestration_strategy", "handoff_pattern"}),
        "required_flag": "run_verified",
    },
}


class AgentMemory(BaseModel):
    """Canonical versioned, tenant- and document-isolated long-term memory record."""

    memory_id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:12]}")
    agent_id: AgentMemoryOwner
    source_agent_id: AgentMemoryOwner
    source_run_id: str
    owner_id: str = "shared"
    workspace_id: str = "default"
    session_id: str = ""
    memory_tier: MemoryTier
    memory_type: str
    document_hashes: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    evidence_hashes: list[str] = Field(default_factory=list)
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    verification_status: str = ""
    model_revision: str = ""
    parser_version: str = Field(default_factory=current_parser_version)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime | None = None
    invalidated_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def normalized_document_hashes(self) -> list[str]:
        return sorted({str(h).strip().lower() for h in self.document_hashes if str(h).strip()})

    def is_active(self, *, now: datetime | None = None) -> bool:
        if self.invalidated_at is not None:
            return False
        ref = now or datetime.now(timezone.utc)
        if self.expires_at is not None:
            exp = self.expires_at if self.expires_at.tzinfo is not None else self.expires_at.replace(tzinfo=timezone.utc)
            if exp <= ref:
                return False
        return True


def validate_memory_write(
    record: AgentMemory,
    *,
    write_context: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """
    Enforce per-agent ownership permissions and strict scientific write gates.
    For `semantic` factual memories, ALL FOUR conditions must hold simultaneously:
      1. confidence >= 0.75
      2. evidence_is_valid (`evidence_ids` AND `evidence_hashes` non-empty)
      3. normalized `verification_status == VerificationStatus.SUPPORTED.value`
      4. document_scope_is_valid (non-empty normalized `document_hashes`)
    """
    ctx = write_context or {}
    policy = AGENT_MEMORY_POLICY.get(record.agent_id)
    if policy is None:
        return False, f"unknown_agent_id:{record.agent_id}"
    if record.memory_tier not in policy["tiers"]:
        return False, f"tier_not_permitted:{record.agent_id}:{record.memory_tier}"
    if record.memory_type not in policy["types"]:
        return False, f"memory_type_not_permitted:{record.agent_id}:{record.memory_type}"
    if not str(record.content or "").strip():
        return False, "empty_content"

    req_flag = policy["required_flag"]
    if not bool(ctx.get(req_flag, False)):
        return False, f"missing_write_condition:{req_flag}"

    if record.memory_tier == "semantic":
        if float(record.confidence) < 0.75:
            return False, "semantic_confidence_below_0.75"
        if ctx.get("evidence_is_valid") is False:
            return False, "semantic_evidence_not_validated"
        if ctx.get("document_scope_is_valid") is False:
            return False, "semantic_document_scope_not_validated"
        clean_eids = [str(e).strip() for e in (record.evidence_ids or []) if str(e).strip()]
        clean_ehashes = [str(h).strip() for h in (record.evidence_hashes or []) if str(h).strip()]
        if not clean_eids or not clean_ehashes or len(clean_eids) != len(clean_ehashes):
            return False, "semantic_missing_valid_evidence"
        norm_status = normalize_verification_status(record.verification_status)
        if norm_status != VerificationStatus.SUPPORTED.value:
            return False, f"semantic_verification_not_supported:{norm_status or 'none'}"
        if not record.normalized_document_hashes():
            return False, "semantic_missing_document_scope"
    else:
        # Supervisor episodic memory also requires verified run completion
        if record.agent_id == "supervisor":
            norm_status = normalize_verification_status(record.verification_status)
            if norm_status != VerificationStatus.SUPPORTED.value:
                return False, f"supervisor_run_not_supported:{norm_status or 'none'}"

    return True, "ok"
