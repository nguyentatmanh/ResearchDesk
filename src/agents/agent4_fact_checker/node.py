"""
Agent 4: Fact-Checker Agent (Scientific NLI Judge & Deterministic Guardrails).
Combines:
  1. SciFact-style NLI Verification (SUPPORT / CONTRADICT / NOT_ENOUGH_INFO).
  2. Deterministic Numerical Verification (prevents metric hallucinations).
  3. Gap Detection (identifies specific missing evidence for iterative re-retrieval).
"""

from __future__ import annotations

import re


from typing import Any, Optional
from core.base_agent import BaseAgent
from core.schemas import collect_extraction_caveats, resolve_verification_status
from core.state import AgentState, ClaimCheckResult, EvidenceGap
from agents.agent4_fact_checker.components.claim_extractor import ClaimExtractor
from agents.agent4_fact_checker.components.judge import FactCheckJudge
from agents.agent4_fact_checker.components.numeric_verifier import verify_numbers_in_claim
from agents.agent4_fact_checker.components.dates import verify_dates_in_claim
from agents.agent4_fact_checker.components.statistical_auditor import audit_statistical_methodology
from tools.python_sandbox import (
    execute_python_code,
    verify_attention_matrix_shapes,
    verify_lora_decomposition,
)
from agents.agent4_fact_checker.components.quote_verifier import (
    verify_quote_in_source_units,
    classify_answer_and_status,
)


class FactCheckerAgent(BaseAgent):
    """Fact-Checker Agent responsible for scientific verification and consensus labeling."""

    def __init__(self, model_path: Optional[str] = None, max_internal_retry: int = 2):
        super().__init__(name="FactCheckerAgent", max_internal_retry=max_internal_retry)
        self.extractor = ClaimExtractor()
        self.judge = FactCheckJudge(model_path=model_path)
        self.logger.info(f"[{self.name}] Khởi tạo FactCheckerAgent hoàn tất.")

    def run(self, state: AgentState) -> dict[str, Any]:
        answer = state.get("answer", "")
        raw_claims = state.get("claims", [])
        evidence_spans = state.get("evidence_spans", [])
        retrieved_docs = state.get("retrieved_docs", [])
        seen_chunks = state.get("seen_chunks", []) or []
        retry_count = state.get("retry_count", 0)
        query = state.get("query", "")
        source_units = state.get("source_units", []) or []

        self.logger.info(f"[{self.name}] Kiểm chứng factual grounding (Retry: {retry_count}).")

        # Extract textual evidence strings
        ev_texts = [e.get("quote", "") if isinstance(e, dict) else str(e) for e in evidence_spans]

        # Combine text from retrieved_docs, seen_chunks, and evidence_spans for thorough evidence checking
        all_sources = list(retrieved_docs) + [c for c in seen_chunks if c not in retrieved_docs]
        unit_texts = [u.get("text", "") for u in source_units if isinstance(u, dict)]
        context_corpus = " ".join([d.get("text", "") for d in all_sources] + ev_texts + unit_texts)

        # 1. Edge Case: Empty Answer
        if not answer or not answer.strip():
            self.logger.warning(f"[{self.name}] Câu trả lời rỗng! Gán nhãn 'not_enough_info'.")
            v_status, v_summary = resolve_verification_status(
                supported_count=0,
                evidence_gap_count=1,
                fact_check_label="not_enough_info",
                answer_status=state.get("answer_status"),
            )
            trace = self.log_action(
                "fact_check_aborted",
                {"reason": "Empty answer", "verification_status": v_status.value},
            )
            return {
                "claims": [],
                "verified_claims": [],
                "rejected_claims": [],
                "evidence_gaps": [EvidenceGap(missing_aspect="Nội dung trống", suggested_query=query).to_dict()],
                "fact_check_label": "not_enough_info",
                "verification_status": v_status.value,
                "verification_summary": v_summary,
                "reasoning_trace": [trace],
            }

        # 2. Extract or Normalize Claims
        claims_to_check = []
        if raw_claims:
            for c in raw_claims:
                text = c.get("text") if isinstance(c, dict) else str(c)
                if text:
                    claims_to_check.append(text)
        if not claims_to_check:
            claims_to_check = self.extractor.extract_claims(answer)
        if not claims_to_check:
            claims_to_check = [answer.strip()]

        # 3. Check Each Claim with NLI Judge & Numeric Verifier
        verified_claims = []
        rejected_claims = []
        evidence_gaps = []
        statuses = []

        for c_text in claims_to_check:
            # Numeric verification
            nums_ok, num_reason = verify_numbers_in_claim(c_text, context_corpus)
            # Date & temporal verification
            dates_ok, date_reason = verify_dates_in_claim(c_text, context_corpus)

            # NLI evaluation
            eval_res = self.judge.judge_claim(c_text, ev_texts, context_corpus)
            status = eval_res["status"]

            # If numbers or dates are ungrounded in context, downgrade support to not_enough_info
            if not nums_ok:
                if status == "support":
                    status = "not_enough_info"
                eval_res["reasoning"] = f"{eval_res.get('reasoning', '')} | {num_reason}"

            if not dates_ok:
                if status == "support":
                    status = "not_enough_info"
                eval_res["reasoning"] = f"{eval_res.get('reasoning', '')} | {date_reason}"

            statuses.append(status)
            claim_result = {
                "claim": c_text,
                "status": status,
                "confidence": eval_res.get("confidence", 0.9),
                "evidence": eval_res.get("evidence", ""),
                "reasoning": eval_res.get("reasoning", ""),
                "numeric_valid": nums_ok,
            }

            if status == "support":
                verified_claims.append(claim_result)
            else:
                rejected_claims.append(claim_result)
                evidence_gaps.append(
                    EvidenceGap(
                        missing_aspect=f"Xác minh nhận định: {c_text[:80]}",
                        suggested_query=f"{c_text[:60]}",
                    ).to_dict()
                )

        # 4. Consensus Decision Logic
        total_claims = len(statuses)
        support_cnt = statuses.count("support")
        contradict_cnt = statuses.count("contradict")
        nei_cnt = statuses.count("not_enough_info")

        if contradict_cnt > 0:
            overall_label = "contradict"
            summary_reason = f"Phát hiện {contradict_cnt}/{total_claims} nhận định mâu thuẫn hoặc số liệu không khớp nguồn."
        elif nei_cnt >= (total_claims / 2):
            overall_label = "not_enough_info"
            summary_reason = f"Có {nei_cnt}/{total_claims} nhận định thiếu bằng chứng xác thực."
        elif support_cnt > (total_claims / 2):
            overall_label = "support"
            summary_reason = f"Đa số {support_cnt}/{total_claims} nhận định đã được kiểm chứng chuẩn xác."
        else:
            overall_label = "not_enough_info"
            summary_reason = "Chưa đạt đa số nhận định có chứng cứ rõ ràng."

        self.logger.info(f"[{self.name}] Phán quyết: {overall_label.upper()} ({summary_reason})")

        trace = self.log_action(
            "fact_checking_verdict",
            {
                "fact_check_label": overall_label,
                "total_claims": total_claims,
                "supported": support_cnt,
                "contradicted": contradict_cnt,
                "not_enough_info": nei_cnt,
                "summary": summary_reason,
            },
        )
        trace["fact_check_label"] = overall_label

        # 5. Senior Peer-Reviewer Statistical Audit
        stat_audit = audit_statistical_methodology(claims_to_check, context_corpus)

        # 6. Formal Mathematical / Tensor Sandbox Verification (Grounded in query/claim numbers)
        code_verif = None
        full_text_to_audit = f"{query} {' '.join(claims_to_check)}"
        
        has_lora_math = any(kw in full_text_to_audit.lower() for kw in ["lora", "low-rank", "phân rã ma trận"]) and bool(re.search(r"\b(?:rank|r\s*=|\d+\s*(?:x|×)\s*\d+)\b", full_text_to_audit, re.IGNORECASE))
        has_attn_math = any(kw in full_text_to_audit.lower() for kw in ["attention", "transformer", "flashattention"]) and bool(re.search(r"\b(?:heads?|qk\^t|chiều ma trận|num_heads)\b", full_text_to_audit, re.IGNORECASE))

        if has_lora_math:
            r_match = re.search(r"\b(?:rank|r)\s*[=:]?\s*(\d+)\b", full_text_to_audit, re.IGNORECASE)
            dim_match = re.search(r"\b(?:dim|dimension|d)\s*[=:]?\s*(\d+)\b", full_text_to_audit, re.IGNORECASE)
            if r_match:
                rank_val = int(r_match.group(1))
                dim_val = int(dim_match.group(1)) if dim_match else 4096
                self.logger.info(f"[{self.name}] Kích hoạt Python Sandbox kiểm chứng LoRA rank={rank_val}, dim={dim_val}...")
                code_verif = verify_lora_decomposition(d_in=dim_val, d_out=dim_val, rank=rank_val)
        elif has_attn_math:
            heads_match = re.search(r"\b(?:heads?|h)\s*[=:]?\s*(\d+)\b", full_text_to_audit, re.IGNORECASE)
            dim_match = re.search(r"\b(?:dim|d_model|d)\s*[=:]?\s*(\d+)\b", full_text_to_audit, re.IGNORECASE)
            if heads_match:
                heads_val = int(heads_match.group(1))
                dim_val = int(dim_match.group(1)) if dim_match else 64
                self.logger.info(f"[{self.name}] Kích hoạt Python Sandbox kiểm chứng Attention heads={heads_val}, dim={dim_val}...")
                code_verif = verify_attention_matrix_shapes(d_model=dim_val, num_heads=heads_val)

        # 7. Classify Answer Status and Generate Short Answer
        status_category, short_ans = classify_answer_and_status(
            query=query,
            verified_claims=verified_claims,
            rejected_claims=rejected_claims,
            source_units=source_units,
        )

        caveats = collect_extraction_caveats(verified_claims, source_units or retrieved_docs, evidence_spans)
        v_status, v_summary = resolve_verification_status(
            supported_count=len(verified_claims),
            contradicted_count=contradict_cnt,
            insufficient_count=nei_cnt,
            evidence_gap_count=len(evidence_gaps),
            fact_check_label=overall_label,
            answer_status=status_category,
            critic_action=state.get("critic_action"),
            extraction_caveats=caveats,
        )
        trace["verification_status"] = v_status.value
        if isinstance(trace.get("details"), dict):
            trace["details"]["verification_status"] = v_status.value

        out_payload = {
            "answer": answer,
            "claims": [{"id": f"claim_{i+1}", "text": c} for i, c in enumerate(claims_to_check)],
            "verified_claims": verified_claims,
            "rejected_claims": rejected_claims,
            "evidence_gaps": evidence_gaps,
            "fact_check_label": overall_label,
            "verification_status": v_status.value,
            "verification_summary": v_summary,
            "answer_status": status_category,
            "short_answer": short_ans,
            "statistical_audit": stat_audit,
            "code_verification": code_verif,
            "reasoning_trace": [trace],
        }
        try:
            from core.memory_retriever import apply_fact_checker_memories

            out_payload, mem_applied_ids = apply_fact_checker_memories(state, out_payload)
            if mem_applied_ids:
                out_payload["reasoning_trace"] = [
                    *out_payload["reasoning_trace"],
                    {
                        "agent": "fact_checker",
                        "action": "agent_memory_applied",
                        "memories_applied": len(mem_applied_ids),
                        "memory_ids_applied": mem_applied_ids,
                    },
                ]
        except Exception:
            pass
        return out_payload
