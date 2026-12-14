"""
Bounded Peer-to-Peer Negotiation Protocol for `supervisor_mode="hybrid_p2p"` (Phase 5C).

Enables direct specialist-to-specialist negotiation (`PeerOffer -> ACCEPT / COUNTER / REJECT`)
without routing every corrective hop through `SupervisorHub`, while strictly preserving:
  - Allowed peer pairs (`ALLOWED_PEER_PAIRS`)
  - Hard round budget (`reflection_limit(state)` — 0 loops when `max_iterations=0`)
  - Document scope isolation (`document_scope` / `pdf_paths`)
  - Duplicate offer signature suppression
  - Automatic escalation back to `SupervisorHub` whenever a peer rejects, reaches disagreement
    after counter-proposal, or hits the peer round cap.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from core.agent_protocol import make_agent_message
from core.coordination import AgentDecision, evaluate_handoff_policy, reflection_limit
from core.document_identity import canonical_path, physical_page, resolve_source


ALLOWED_PEER_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("reader", "retrieval"),
    ("summarizer", "retrieval"),
    ("fact_checker", "retrieval"),
    ("writer", "summarizer"),
})


@dataclass(frozen=True)
class PeerOffer:
    offer_id: str
    sender: str
    recipient: str
    reason: str
    requested_query: str
    focus: tuple[str, ...] = ()
    missing_attributes: tuple[str, ...] = ()
    missing_units: tuple[str, ...] = ()
    document_scope: tuple[str, ...] = ()
    max_cost: int = 1
    round_index: int = 0

    def signature(self) -> str:
        raw = "|".join([
            self.sender,
            self.recipient,
            self.requested_query.strip().casefold(),
            ",".join(sorted(canonical_path(p) for p in self.document_scope)),
            ",".join(sorted(self.missing_attributes)),
            ",".join(sorted(self.missing_units)),
            ",".join(sorted(self.focus[:3])),
        ])
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return {
            "offer_id": self.offer_id,
            "sender": self.sender,
            "recipient": self.recipient,
            "reason": self.reason,
            "requested_query": self.requested_query,
            "focus": list(self.focus),
            "missing_attributes": list(self.missing_attributes),
            "missing_units": list(self.missing_units),
            "document_scope": list(self.document_scope),
            "max_cost": self.max_cost,
            "round_index": self.round_index,
            "signature": self.signature(),
        }


@dataclass(frozen=True)
class PeerResponse:
    offer_id: str
    responder: str
    status: str  # "accept" | "counter" | "reject"
    reason: str
    refined_query: str = ""
    estimated_cost: int = 1
    candidate_pages: tuple[int, ...] = ()
    candidate_locations: tuple[tuple[str, str, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "offer_id": self.offer_id,
            "responder": self.responder,
            "status": self.status,
            "reason": self.reason,
            "refined_query": self.refined_query,
            "estimated_cost": self.estimated_cost,
            "candidate_pages": list(self.candidate_pages),
            "candidate_locations": [list(loc) for loc in self.candidate_locations],
        }


@dataclass
class PeerNegotiationOutcome:
    status: str  # "accepted" | "rejected" | "escalate_to_hub"
    sender: str
    recipient: str
    offer: PeerOffer
    responses: list[PeerResponse] = field(default_factory=list)
    agreed_query: str = ""
    agreed_focus: tuple[str, ...] = ()
    candidate_pages: tuple[int, ...] = ()
    candidate_locations: tuple[tuple[str, str, int], ...] = ()
    trace_events: list[dict[str, Any]] = field(default_factory=list)
    agent_messages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "sender": self.sender,
            "recipient": self.recipient,
            "offer_id": self.offer.offer_id,
            "signature": self.offer.signature(),
            "agreed_query": self.agreed_query,
            "agreed_focus": list(self.agreed_focus),
            "candidate_pages": list(self.candidate_pages),
            "candidate_locations": [list(loc) for loc in self.candidate_locations],
            "responses": [r.to_dict() for r in self.responses],
            "round_index": self.offer.round_index,
        }


def _collect_scope_paths(state: Mapping[str, Any]) -> tuple[str, ...]:
    paths: list[str] = []
    for p in (state.get("pdf_paths") or []):
        if isinstance(p, str) and p.strip() and p not in paths:
            paths.append(p)
    if state.get("pdf_path") and isinstance(state.get("pdf_path"), str):
        p0 = str(state["pdf_path"]).strip()
        if p0 and p0 not in paths:
            paths.append(p0)
    return tuple(paths)


def _already_negotiated_signatures(state: Mapping[str, Any]) -> set[str]:
    sigs: set[str] = set()
    for ev in (state.get("reasoning_trace") or []):
        if isinstance(ev, Mapping) and ev.get("action") in {"peer_offer_accepted", "peer_offer_rejected"}:
            sig = str(ev.get("signature") or "").strip()
            if sig:
                sigs.add(sig)
    return sigs


def _retrieval_local_capability_check(
    offer: PeerOffer,
    state: Mapping[str, Any],
) -> PeerResponse:
    """
    Recipient (`retrieval`) autonomously evaluates a peer offer from `reader` or `fact_checker`
    against the active document scope and already-seen pages without consulting SupervisorHub.
    """
    if state.get("no_new_evidence"):
        return PeerResponse(
            offer_id=offer.offer_id,
            responder="retrieval",
            status="reject",
            reason="no_new_evidence_remaining_in_scope",
            estimated_cost=0,
        )

    scope_paths = offer.document_scope or _collect_scope_paths(state)
    if not scope_paths:
        return PeerResponse(
            offer_id=offer.offer_id,
            responder="retrieval",
            status="reject",
            reason="empty_document_scope",
            estimated_cost=0,
        )

    # Probe local cached/parsed chunks in document scope for unseen pages or matching target keywords
    versions = {canonical_path(d.get("path")): str(d.get("sha256") or d.get("document_sha256") or "")
                for d in state.get("document_scope") or [] if isinstance(d, Mapping)}
    docs = [{"id": canonical_path(p), "path": p, "sha256": versions.get(canonical_path(p), "")}
            for p in scope_paths]
    seen_pages = set()
    seen_chunks = set()
    for unit in state.get("source_units") or state.get("retrieved_docs") or []:
        if not isinstance(unit, Mapping):
            continue
        page = physical_page(unit.get("page_no", unit.get("page")))
        source = resolve_source(unit, docs)
        if not source.document or page is None:
            continue
        location = (source.document_id, source.document["sha256"], page)
        if unit.get("chunk_id"):
            seen_chunks.add((location, unit["chunk_id"]))
        else:
            seen_pages.add(location)
    probe_terms = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9À-ỹ]{3,}", " ".join([offer.requested_query, *offer.missing_units, *offer.missing_attributes]))
    ]

    locations: list[tuple[str, str, int]] = []
    has_unseen_pages = False
    unknown = False
    from core.tools import load_or_parse_selected_pdf

    for doc in docs:
        try:
            if not os.path.isfile(doc["path"]):
                unknown = True
                continue
            chunks = load_or_parse_selected_pdf(doc["path"]) or []
        except (OSError, ValueError, RuntimeError):
            unknown = True
            continue
        for chunk in chunks:
            if not isinstance(chunk, Mapping):
                continue
            page = physical_page(chunk.get("page_no", chunk.get("page")))
            if page is None:
                unknown = True
                continue
            location = (doc["id"], doc["sha256"], page)
            if location in seen_pages or (location, chunk.get("chunk_id") or chunk.get("id")) in seen_chunks:
                continue
            has_unseen_pages = True
            text = str(chunk.get("text") or "").lower()
            if (not probe_terms or any(term in text for term in probe_terms)) and location not in locations:
                locations.append(location)
    candidate_pages = sorted({loc[-1] for loc in locations})
    if unknown and not has_unseen_pages:
        return PeerResponse(offer.offer_id, "retrieval", "reject", "document_availability_unknown", estimated_cost=0)

    if candidate_pages:
        return PeerResponse(
            offer_id=offer.offer_id,
            responder="retrieval",
            status="accept",
            reason=f"candidate_unseen_pages_available:{candidate_pages[:4]}",
            refined_query=offer.requested_query,
            estimated_cost=1,
            candidate_pages=tuple(candidate_pages[:6]),
            candidate_locations=tuple(locations[:6]),
        )

    if has_unseen_pages:
        # Offer a counter-proposal with broader attribute/unit keywords to search unseen pages
        extra_kw = " ".join(dict.fromkeys([*offer.missing_units, *offer.missing_attributes, *offer.focus]))
        broadened = f"{offer.requested_query} {extra_kw}".strip()
        return PeerResponse(
            offer_id=offer.offer_id,
            responder="retrieval",
            status="counter",
            reason="broaden_query_for_unseen_pages",
            refined_query=broadened[:240],
            estimated_cost=1,
        )

    return PeerResponse(
        offer_id=offer.offer_id,
        responder="retrieval",
        status="reject",
        reason="all_pages_in_scope_already_inspected_without_target",
        estimated_cost=0,
    )


def _summarizer_local_capability_check(
    offer: PeerOffer,
    state: Mapping[str, Any],
) -> PeerResponse:
    """Recipient (`summarizer`) evaluates a direct revision offer from `writer`."""
    units = state.get("source_units") or []
    if not units:
        return PeerResponse(
            offer_id=offer.offer_id,
            responder="summarizer",
            status="reject",
            reason="no_source_units_to_revise_from",
            estimated_cost=0,
        )
    return PeerResponse(
        offer_id=offer.offer_id,
        responder="summarizer",
        status="accept",
        reason="can_revise_draft_from_verified_source_units",
        refined_query=offer.requested_query or str(state.get("query") or ""),
        estimated_cost=1,
    )


def evaluate_peer_offer_by_recipient(offer: PeerOffer, state: Mapping[str, Any]) -> PeerResponse:
    if offer.recipient == "retrieval":
        return _retrieval_local_capability_check(offer, state)
    if offer.recipient == "summarizer":
        return _summarizer_local_capability_check(offer, state)
    return PeerResponse(
        offer_id=offer.offer_id,
        responder=offer.recipient,
        status="reject",
        reason=f"unsupported_peer_recipient:{offer.recipient}",
        estimated_cost=0,
    )


def negotiate_peer_handoff(
    sender: str,
    recipient: str,
    state: Mapping[str, Any],
    update: Mapping[str, Any],
    *,
    reason: str = "",
    focus: tuple[str, ...] = (),
    max_peer_rounds: int | None = None,
    decision: Mapping[str, Any] | None = None,
) -> PeerNegotiationOutcome | None:
    """
    Execute bounded direct specialist-to-specialist negotiation (`OFFER -> ACCEPT/COUNTER/REJECT`).
    Returns None when the pair is not allowed or when peer/reflection budget is exhausted (e.g. `max_iterations=0`).
    """
    s_role = str(sender or "").strip().lower()
    r_role = str(recipient or "").strip().lower()
    if (s_role, r_role) not in ALLOWED_PEER_PAIRS:
        return None

    # An agent may supply fresh evidence and gaps, never its own allowance or document scope.
    merged = dict(state)
    for key in ("evidence_gaps", "source_units", "retrieved_docs", "no_new_evidence", "verification_status"):
        if key in update:
            merged[key] = update[key]
    limit = reflection_limit(merged)
    eff_cap = limit if max_peer_rounds is None else min(limit, max(0, int(max_peer_rounds)))
    retry_used = int(merged.get("retry_count") or 0)
    peer_used = int(merged.get("peer_negotiation_rounds") or 0)
    if eff_cap <= 0 or retry_used >= eff_cap or peer_used >= eff_cap:
        return None

    proposal = decision or AgentDecision(
        source_agent=s_role,
        target_agent=r_role,
        action="revise_draft" if r_role == "summarizer" else "request_more_evidence",
        reason=reason, focus=focus, round_index=retry_used,
    )
    handoff, audit = evaluate_handoff_policy(proposal, merged, expected_sender=s_role)
    if not handoff or handoff.recipient != r_role or not audit or not audit["approved"]:
        return None

    gaps = [g for g in (merged.get("evidence_gaps") or []) if isinstance(g, Mapping)]
    missing_attrs = tuple(dict.fromkeys(
        str(a) for g in gaps for a in (g.get("missing_attributes") or []) if str(a).strip()
    ))
    missing_units = tuple(dict.fromkeys(
        str(u) for g in gaps for u in (g.get("missing_units") or []) if str(u).strip()
    ))
    suggested_q = next(
        (str(g.get("suggested_query") or "").strip() for g in gaps if str(g.get("suggested_query") or "").strip()),
        "",
    ) or (focus[0] if focus else str(merged.get("query") or ""))

    offer_id = f"peer_{s_role}_{r_role}_r{retry_used}_{peer_used + 1}"
    offer = PeerOffer(
        offer_id=offer_id,
        sender=s_role,
        recipient=r_role,
        reason=reason or "peer_requested_correction",
        requested_query=suggested_q[:240],
        focus=tuple(str(f) for f in focus[:4] if str(f).strip()),
        missing_attributes=missing_attrs,
        missing_units=missing_units,
        document_scope=_collect_scope_paths(merged),
        max_cost=1,
        round_index=retry_used,
    )

    sig = offer.signature()
    if sig in _already_negotiated_signatures(merged):
        return None

    run_id = str(merged.get("run_id") or "").strip() or None
    trace_events: list[dict[str, Any]] = [
        audit,
        {
            "action": "peer_offer_sent",
            "agent": s_role,
            "sender": s_role,
            "recipient": r_role,
            "offer_id": offer.offer_id,
            "signature": sig,
            "requested_query": offer.requested_query,
            "missing_attributes": list(offer.missing_attributes),
            "missing_units": list(offer.missing_units),
            "retry_count": retry_used,
        }
    ]
    messages: list[dict[str, Any]] = [
        make_agent_message(
            sender=s_role,
            recipient=r_role,
            kind="peer_offer",
            action="peer_negotiate",
            reason=offer.reason,
            run_id=run_id,
            focus=offer.focus or (offer.requested_query,),
            summary={"offer_id": offer.offer_id, "missing_attributes": list(offer.missing_attributes)},
            round_index=retry_used,
        )
    ]

    resp1 = evaluate_peer_offer_by_recipient(offer, merged)
    responses = [resp1]

    if resp1.offer_id != offer.offer_id or resp1.responder != r_role or not 0 <= resp1.estimated_cost <= offer.max_cost:
        return None
    if resp1.status == "accept":
        agreed_q = resp1.refined_query or offer.requested_query
        trace_events.append({
            "action": "peer_offer_accepted",
            "agent": r_role,
            "sender": s_role,
            "recipient": r_role,
            "offer_id": offer.offer_id,
            "signature": sig,
            "agreed_query": agreed_q,
            "candidate_pages": list(resp1.candidate_pages),
            "reason": resp1.reason,
            "retry_count": retry_used,
        })
        messages.append(
            make_agent_message(
                sender=r_role,
                recipient=s_role,
                kind="peer_accept",
                action="peer_accept",
                reason=resp1.reason,
                run_id=run_id,
                focus=(agreed_q,),
                summary={"offer_id": offer.offer_id, "candidate_pages": list(resp1.candidate_pages)},
                round_index=retry_used,
            )
        )
        return PeerNegotiationOutcome(
            status="accepted",
            sender=s_role,
            recipient=r_role,
            offer=offer,
            responses=responses,
            agreed_query=agreed_q,
            agreed_focus=tuple(dict.fromkeys([agreed_q, *offer.focus]))[:4],
            candidate_pages=resp1.candidate_pages,
            candidate_locations=resp1.candidate_locations,
            trace_events=trace_events,
            agent_messages=messages,
        )

    if resp1.status == "counter":
        trace_events.append({
            "action": "peer_counter_proposed",
            "agent": r_role,
            "sender": r_role,
            "recipient": s_role,
            "offer_id": offer.offer_id,
            "signature": sig,
            "refined_query": resp1.refined_query,
            "reason": resp1.reason,
            "retry_count": retry_used,
        })
        # Sender accepts counter-proposal if estimated_cost <= max_cost and refined_query is non-empty
        if resp1.estimated_cost <= offer.max_cost and resp1.refined_query.strip():
            agreed_q = resp1.refined_query.strip()
            _, counter_audit = evaluate_handoff_policy(AgentDecision(
                source_agent=s_role, target_agent=r_role, action=audit["proposed_action"],
                reason=reason, focus=(agreed_q,), round_index=retry_used,
            ), merged, expected_sender=s_role)
            if not counter_audit or not counter_audit["approved"]:
                return None
            trace_events.append({
                "action": "peer_offer_accepted",
                "agent": s_role,
                "sender": s_role,
                "recipient": r_role,
                "offer_id": offer.offer_id,
                "signature": sig,
                "agreed_query": agreed_q,
                "reason": "sender_accepted_counter_proposal",
                "retry_count": retry_used,
            })
            messages.append(
                make_agent_message(
                    sender=s_role,
                    recipient=r_role,
                    kind="peer_accept",
                    action="peer_counter_accepted",
                    reason="sender_accepted_counter_proposal",
                    run_id=run_id,
                    focus=(agreed_q,),
                    summary={"offer_id": offer.offer_id},
                    round_index=retry_used,
                )
            )
            return PeerNegotiationOutcome(
                status="accepted",
                sender=s_role,
                recipient=r_role,
                offer=offer,
                responses=responses,
                agreed_query=agreed_q,
                agreed_focus=tuple(dict.fromkeys([agreed_q, *offer.focus]))[:4],
                candidate_pages=resp1.candidate_pages,
            candidate_locations=resp1.candidate_locations,
                trace_events=trace_events,
                agent_messages=messages,
            )

    # Rejected or disagreement -> escalate cleanly to SupervisorHub
    trace_events.append({
        "action": "peer_offer_rejected",
        "agent": r_role,
        "sender": s_role,
        "recipient": r_role,
        "offer_id": offer.offer_id,
        "signature": sig,
        "reason": resp1.reason,
        "escalate_to": "supervisor",
        "retry_count": retry_used,
    })
    messages.append(
        make_agent_message(
            sender=r_role,
            recipient="supervisor",
            kind="peer_reject",
            action="escalate_to_hub",
            reason=resp1.reason,
            run_id=run_id,
            summary={"offer_id": offer.offer_id},
            round_index=retry_used,
        )
    )
    return PeerNegotiationOutcome(
        status="rejected",
        sender=s_role,
        recipient=r_role,
        offer=offer,
        responses=responses,
        trace_events=trace_events,
        agent_messages=messages,
    )
