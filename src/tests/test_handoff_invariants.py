import pytest

from core.coordination import AgentDecision, evaluate_handoff_policy, next_handoff_budgets
from core.peer_negotiation import negotiate_peer_handoff


def offer():
    return AgentDecision(source_agent="writer", target_agent="summarizer",
                         action="revise_draft", reason="audit_gap")


def state():
    return dict(query="Repair draft", source_units=[{"text": "Latency is 25 ms."}], max_reflection_loops=3)


@pytest.mark.parametrize("limit", [
    {"handoff_budget_limits": {"total": 0}}, {"handoff_budgets": {"total": 3}},
    {"disabled_agent_handoffs": ["writer"]}, {"cancelled": True},
    {"processing_status": "cancelled"}, {"budget_exhausted": True},
])
def test_peer_cannot_supply_own_allowance(limit):
    ctx = {**state(), **limit}
    _, audit = evaluate_handoff_policy(offer(), ctx, expected_sender="writer")
    assert not audit["approved"]
    peer = negotiate_peer_handoff("writer", "summarizer", ctx,
        {"disabled_agent_handoffs": [], "cancelled": False, "handoff_budgets": {},
         "budget_exhausted": False, "handoff_budget_limits": {"total": 99}}, reason="audit_gap")
    assert peer is None


def test_replayed_decision_cannot_cost_twice_across_modes():
    ctx = state()
    handoff, audit = evaluate_handoff_policy(offer(), ctx, expected_sender="writer")
    assert handoff and audit["approved"]
    ctx["reasoning_trace"] = [{"action": "agent_handoff", "signature": offer().compute_canonical_signature()}]
    ctx["handoff_budgets"] = next_handoff_budgets({}, "revise")
    assert not evaluate_handoff_policy(offer(), ctx)[0]
    assert negotiate_peer_handoff("writer", "summarizer", ctx, {}, reason="audit_gap") is None
    assert ctx["handoff_budgets"]["total"] == 1
