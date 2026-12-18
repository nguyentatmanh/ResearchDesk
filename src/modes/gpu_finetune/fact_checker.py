"""Fine-tuned NLI classifier for the gpu_finetune execution mode."""

from typing import Any

from core.base_agent import BaseAgent
from core.state import AgentState
from core.verifier import review_claims, specialist_nli
from utils.llm_client import llm_client


class GPUFinetuneFactCheckerAgent(BaseAgent):
    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUFinetuneFactCheckerAgent", max_internal_retry=max_internal_retry)

    def _review(
        self,
        pairs,
        *,
        generator_model_family: str | None = None,
        escalation_tracker: dict[str, bool] | None = None,
    ):
        rows = specialist_nli(
            pairs,
            llm_client,
            finetuned=True,
            generator_model_family=generator_model_family,
        )
        if escalation_tracker is not None and any(
            isinstance(r, dict) and r.get("verifier_source") == "qwen3_cross_lingual_nli"
            for r in rows
        ):
            escalation_tracker["used_qwen_escalation"] = True
        return rows

    def run(self, state: AgentState) -> dict[str, Any]:
        gen_family = str(state.get("generator_model_family") or "unknown")
        tracker = {"used_qwen_escalation": False, "received_nli_verdict": False}
        reviewer = None
        if self.settings.REMOTE_INFERENCE_URL:
            if getattr(self._review, "__func__", None) is GPUFinetuneFactCheckerAgent._review:
                def _tracked_review(pairs):
                    rows = self._review(
                        pairs,
                        generator_model_family=gen_family,
                        escalation_tracker=tracker,
                    )
                    if rows:
                        tracker["received_nli_verdict"] = True
                    return rows
                reviewer = _tracked_review
            else:
                reviewer = self._review
                tracker["received_nli_verdict"] = True
        result = review_claims(state, reviewer)
        if reviewer is None:
            result["verifier_model_family"] = "deterministic_guard"
        elif tracker["used_qwen_escalation"]:
            result["verifier_model_family"] = "bge_nli+qwen3_escalation"
        elif tracker["received_nli_verdict"]:
            result["verifier_model_family"] = "bge_nli"
        else:
            result["verifier_model_family"] = "deterministic_guard"
        result.setdefault("reasoning_trace", []).append(
            self.log_action("gpu_finetune_fact_check_completed", {
                "label": result["fact_check_label"],
                "verification_status": result.get("verification_status"),
                "verified_count": len(result["verified_claims"]),
                "rejected_count": len(result["rejected_claims"]),
                "generator_model_family": gen_family,
                "verifier_model_family": result["verifier_model_family"],
                "used_qwen_escalation": tracker["used_qwen_escalation"],
            }))
        return result
