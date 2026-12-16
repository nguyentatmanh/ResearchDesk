"""
CPU Max Mode - Fact Checker Agent.
Full Scientific NLI Verification:
  - MiniCheck-style NLI Judge.
  - Deterministic Numeric and Date Verifiers.
  - Statistical Methodology Auditor & Python Sandbox.
"""

from __future__ import annotations

import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, Callable

from core.base_agent import BaseAgent
from core.config import get_run_settings
from core.schemas import collect_extraction_caveats, resolve_verification_status
from core.state import AgentState, EvidenceGap
from core.verifier import review_abstention, review_claims
from agents.agent4_fact_checker.components.claim_extractor import ClaimExtractor
from agents.agent4_fact_checker.components.judge import FactCheckJudge
from agents.agent4_fact_checker.components.numeric_verifier import verify_numbers_in_claim
from agents.agent4_fact_checker.components.dates import verify_dates_in_claim
from utils.logger import logger


_LOCAL_NLI_LOCK = threading.Lock()
_LOCAL_NLI_CACHE: dict[str, tuple[Any, Any, str, dict[int, str]]] = {}
_LOCAL_NLI_FAILED: set[str] = set()

_NLI_MATH_SYMBOL_MAP = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ϵ": "epsilon", "ε": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "Θ": "Theta", "λ": "lambda", "μ": "mu",
    "ν": "nu", "π": "pi", "ρ": "rho", "σ": "sigma", "Σ": "Sigma", "τ": "tau",
    "φ": "phi", "ϕ": "phi", "ω": "omega", "Ω": "Omega",
    "−": "-", "–": "-", "—": "-", "×": " x ", "·": " * ", "⊙": " * ",
    "≤": "<=", "≥": ">=", "∈": " in ", "←": " = ",
}
_NLI_SCRIPT_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "01234567890123456789-+")


def _normalize_math_for_nli(text: str) -> str:
    """Unifies LaTeX math (e.g. `$\\alpha = 0.001$`, `10^{-8}`) and PDF Unicode math
    (`α = 0.001`, `10−8`) ONLY for the local NLI tokenizer input without altering quotes/bboxes."""
    s = str(text or "")
    if not s:
        return ""
    s = s.replace("$$", " ").replace("$", " ")
    s = re.sub(r"\\(?:hat|bar|tilde|vec|mathbf|mathrm|mathcal|text|operatorname)\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\times\b", " x ", s)
    s = re.sub(r"\\cdot\b", " * ", s)
    s = re.sub(r"\\(?:leq|le)\b", "<=", s)
    s = re.sub(r"\\(?:geq|ge)\b", ">=", s)
    s = re.sub(r"\\in\b", " in ", s)
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    s = re.sub(r"_\{([^}]*)\}", r"_\1", s)
    s = re.sub(r"\^\{([^}]*)\}", r"^\1", s)
    # Remove combining accents placed on single math variables (e.g. L̂ -> L) while preserving Vietnamese words
    s = re.sub(r"(?<=[A-Za-z])[\u0302\u0304\u0303](?=_[A-Za-z0-9]|[^A-Za-zÀ-ỹ]|$)", "", unicodedata.normalize("NFD", s))
    s = unicodedata.normalize("NFC", s)
    for sym, rep in _NLI_MATH_SYMBOL_MAP.items():
        if sym in s:
            s = s.replace(sym, rep)
    s = s.translate(_NLI_SCRIPT_TRANS)
    # Harmonize variable subscripts like `beta_1` <-> `beta1`
    s = re.sub(r"\b(alpha|beta|gamma|delta|epsilon|theta|sigma|lambda)_(\d+)\b", r"\1\2", s, flags=re.IGNORECASE)
    s = re.sub(r"(\b10)\s*-\s*(\d+)\b", r"\1^-\2", s)
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _harmonize_nli_pair(premise: str, hypothesis: str) -> tuple[str, str]:
    """Normalizes math/symbols and decimal separators ONLY for NLI tokenizer input.
    Fixes Vietnamese/English decimal comma vs dot mismatch (e.g. '59,23%' vs '59.23%'),
    which causes XLM-R/BGE to misclassify identical numbers as CONTRADICT (p>0.95).
    Never alters actual numeric values, displayed quotes, or PDF bboxes."""
    p = _normalize_math_for_nli(premise)
    h = _normalize_math_for_nli(hypothesis)
    if not p or not h:
        return p, h
    p = re.sub(r"(?<!\d)(\d+),(\d{1,2})\s*%", r"\1.\2%", p)
    h = re.sub(r"(?<!\d)(\d+),(\d{1,2})\s*%", r"\1.\2%", h)
    p = re.sub(r"(?<!\d)0,(\d+)\b", r"0.\1", p)
    h = re.sub(r"(?<!\d)0,(\d+)\b", r"0.\1", h)
    p_dots = set(re.findall(r"(?<!\d)(\d+)\.(\d+)(?!\d)", p))
    h_dots = set(re.findall(r"(?<!\d)(\d+)\.(\d+)(?!\d)", h))
    p_commas = set(re.findall(r"(?<!\d)(\d+),(\d+)(?!\d)", p))
    h_commas = set(re.findall(r"(?<!\d)(\d+),(\d+)(?!\d)", h))
    for d1, d2 in (p_dots & h_commas):
        h = re.sub(rf"(?<!\d){re.escape(d1)},{re.escape(d2)}(?!\d)", f"{d1}.{d2}", h)
    for d1, d2 in (h_dots & p_commas):
        p = re.sub(rf"(?<!\d){re.escape(d1)},{re.escape(d2)}(?!\d)", f"{d1}.{d2}", p)
    return p, h


_NLI_EVAL_OR_POLARITY_RE = re.compile(
    r"\b(?:không|chưa|chẳng|chả|chỉ|thấp|cao|nhất|tốt|kém|hơn|vượt|ít|nhiều|"
    r"giảm|tăng|đáng\s+kể|sai|nhầm|mâu\s+thuẫn|"
    r"not|never|no|nor|without|neither|only|just|low|high|lower|higher|lowest|highest|"
    r"best|worst|better|worse|outperform\w*|exceed\w*|superior|inferior|false|wrong|incorrect)\b",
    re.IGNORECASE,
)


def _neutralize_evaluative_tone_for_nli(premise: str, hypothesis: str) -> str | None:
    """When a neutral quantitative claim (no polarity/evaluative/comparative words) matches
    all deterministic numeric, entity-value, and semantic guards against a premise that wraps
    the measurement in non-negating Vietnamese/English tone hedges (e.g. 'lại chỉ đạt độ chính xác
    thấp là 59.23%'), returns a tone-neutralized premise for a second NLI check so ViFactCheck
    qualifier artifacts do not cause false CONTRADICT verdicts."""
    if not premise or not hypothesis or _NLI_EVAL_OR_POLARITY_RE.search(hypothesis):
        return None
    from core.claim_semantics import check_sentence_entailment_guards
    from core.verifier import (
        check_entity_value_binding,
        check_numerical_and_date_consistency,
        extract_numbers_and_years,
    )

    if not extract_numbers_and_years(hypothesis):
        return None
    if not check_numerical_and_date_consistency(hypothesis, premise)[0]:
        return None
    if not check_entity_value_binding(hypothesis, premise)[0]:
        return None
    if not check_sentence_entailment_guards(hypothesis, premise, qualitative_comparatives=False)[0]:
        return None

    cleaned = premise
    cleaned = re.sub(r"\blại\s+chỉ\s+(đạt)\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bchỉ\s+(đạt)\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(độ\s+chính\s+xác|hiệu\s+suất|kết\s+quả|điểm\s+số|tỷ\s+lệ)\s+"
        r"(?:rất\s+|khá\s+|tương\s+đối\s+)?(?:thấp|cao)(?:\s+nhất)?\s+(là)\b",
        r"\1 \2",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(mức|ngưỡng)\s+(?:rất\s+|khá\s+|tương\s+đối\s+)?(?:thấp|cao)(?:\s+nhất)?\s+(là)\b",
        r"\1 \2",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\bonly\s+(achiev\w*|reach\w*|obtain\w*|yield\w*)\s+(?:a\s+)?(?:very\s+|relatively\s+)?(?:low|modest|poor)\b",
        r"\1",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if cleaned != premise else None


def _canonical_nli_label(raw_label: str) -> str:
    low = str(raw_label or "").strip().lower()
    if low in {"support", "supported", "entailment", "entailed"} or "entail" in low or "support" in low:
        return "SUPPORT"
    if low in {"contradict", "contradicted", "contradiction", "refuted", "refute"} or "contra" in low:
        return "CONTRADICT"
    return "NOT_ENOUGH_INFO"


def _load_local_nli_bundle(model_path: str) -> tuple[Any, Any, str, dict[int, str]] | None:
    resolved = str(Path(model_path).resolve())
    if resolved in _LOCAL_NLI_CACHE:
        return _LOCAL_NLI_CACHE[resolved]
    if resolved in _LOCAL_NLI_FAILED or not Path(resolved).is_dir():
        return None
    with _LOCAL_NLI_LOCK:
        if resolved in _LOCAL_NLI_CACHE:
            return _LOCAL_NLI_CACHE[resolved]
        if resolved in _LOCAL_NLI_FAILED:
            return None
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            use_cuda = bool(torch.cuda.is_available())
            device = "cuda:0" if use_cuda else "cpu"
            dtype = torch.float16 if use_cuda else torch.float32
            tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
            try:
                model = AutoModelForSequenceClassification.from_pretrained(resolved, dtype=dtype, local_files_only=True)
            except TypeError:
                model = AutoModelForSequenceClassification.from_pretrained(resolved, torch_dtype=dtype, local_files_only=True)
            try:
                model.to(device)
            except RuntimeError:
                device = "cpu"
                model = model.to(dtype=torch.float32).to("cpu")
            model.eval()
            id2label = {
                int(k): _canonical_nli_label(v)
                for k, v in (getattr(model.config, "id2label", None) or {}).items()
            }
            if not id2label:
                id2label = {0: "CONTRADICT", 1: "NOT_ENOUGH_INFO", 2: "SUPPORT"}
            bundle = (tokenizer, model, device, id2label)
            _LOCAL_NLI_CACHE[resolved] = bundle
            logger.info("[CPU Max FactChecker] Loaded local multilingual NLI model from %s on %s", resolved, device)
            return bundle
        except Exception as exc:
            _LOCAL_NLI_FAILED.add(resolved)
            logger.warning("[CPU Max FactChecker] Failed to load local NLI model from %s (%s); using deterministic fallback.", resolved, exc)
            return None


def _get_local_nli_reviewer() -> Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None:
    if os.getenv("PYTEST_CURRENT_TEST") and not os.getenv("ALLOW_LOCAL_NLI_IN_TESTS"):
        return None
    cfg = get_run_settings()
    model_path = str(getattr(cfg, "LOCAL_NLI_MODEL_PATH", "") or os.getenv("LOCAL_NLI_MODEL_PATH", "")).strip()
    if not model_path:
        return None
    bundle = _load_local_nli_bundle(model_path)
    if bundle is None:
        return None
    tokenizer, model, device, id2label = bundle

    def _score_batch(prems: list[str], hyps: list[str]) -> list[list[float]]:
        import torch

        with _LOCAL_NLI_LOCK:
            enc = tokenizer(
                prems,
                hyps,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.inference_mode():
                logits = model(**enc).logits
                return torch.softmax(logits.float(), dim=-1).detach().cpu().tolist()

    def _review(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not pairs:
            return []

        norm_pairs = [
            _harmonize_nli_pair(str(p.get("evidence") or ""), str(p.get("claim") or ""))
            for p in pairs
        ]
        premises = [np[0] for np in norm_pairs]
        hypotheses = [np[1] for np in norm_pairs]
        probs = _score_batch(premises, hypotheses)
        support_idx = next((idx for idx, lbl in id2label.items() if lbl == "SUPPORT"), None)
        out: list[dict[str, Any]] = []
        retry_indices: list[int] = []
        retry_prems: list[str] = []
        retry_hyps: list[str] = []
        for idx, (pair, row_probs) in enumerate(zip(pairs, probs)):
            best_idx = max(range(len(row_probs)), key=lambda i: row_probs[i])
            verdict = id2label.get(best_idx, "NOT_ENOUGH_INFO")
            conf = float(row_probs[best_idx])
            support_prob = (
                float(row_probs[support_idx])
                if (support_idx is not None and support_idx < len(row_probs))
                else (conf if verdict == "SUPPORT" else 0.0)
            )
            if verdict != "SUPPORT":
                cleaned_prem = _neutralize_evaluative_tone_for_nli(premises[idx], hypotheses[idx])
                if cleaned_prem:
                    retry_indices.append(idx)
                    retry_prems.append(cleaned_prem)
                    retry_hyps.append(hypotheses[idx])
            # Prevent noisy coin-flip CONTRADICT (<0.55) from poisoning report status to CONTRADICTED;
            # still fails closed as NOT_ENOUGH_INFO (never promotes to SUPPORT).
            if verdict == "CONTRADICT" and conf < 0.55:
                verdict = "NOT_ENOUGH_INFO"
            out.append({
                "claim_id": pair["claim_id"],
                "status": verdict,
                "quote": pair.get("evidence", ""),
                "confidence": round(conf, 3),
                "support_prob": round(support_prob, 3),
                "rationale": f"Local NLI ({device}): {verdict} (p={conf:.2f})",
                "verifier_source": "local_nli_encoder",
            })
        if retry_indices:
            retry_probs = _score_batch(retry_prems, retry_hyps)
            for out_idx, row_probs in zip(retry_indices, retry_probs):
                best_idx = max(range(len(row_probs)), key=lambda i: row_probs[i])
                verdict = id2label.get(best_idx, "NOT_ENOUGH_INFO")
                conf = float(row_probs[best_idx])
                support_prob = (
                    float(row_probs[support_idx])
                    if (support_idx is not None and support_idx < len(row_probs))
                    else (conf if verdict == "SUPPORT" else 0.0)
                )
                if verdict == "SUPPORT" and conf >= 0.65:
                    out[out_idx]["status"] = "SUPPORT"
                    out[out_idx]["confidence"] = round(conf, 3)
                    out[out_idx]["support_prob"] = round(support_prob, 3)
                    out[out_idx]["rationale"] = f"Local NLI ({device}): SUPPORT (p={conf:.2f})"
        return out

    return _review


class CPUMaxFactCheckerAgent(BaseAgent):
    """Fact Checker Agent for CPU Max: Full scientific NLI and validation suite."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="CPUMaxFactCheckerAgent", max_internal_retry=max_internal_retry)
        self.extractor = ClaimExtractor()
        self.judge = FactCheckJudge()

    def run(self, state: AgentState) -> dict[str, Any]:
        answer = state.get("answer", "")
        raw_claims = state.get("claims", [])
        evidence_spans = state.get("evidence_spans", [])
        retrieved_docs = state.get("retrieved_docs", [])
        seen_chunks = state.get("seen_chunks", []) or []
        retry_count = state.get("retry_count", 0)
        query = state.get("query", "")
        source_units = state.get("source_units", []) or []

        self.logger.info(f"[CPU Max FactChecker] Verifying claims (Retry: {retry_count})")

        if not answer or not answer.strip():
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

        if self.judge.classifier is None:
            local_reviewer = _get_local_nli_reviewer()
            result = review_claims(state, local_reviewer)
            result["verifier_model_family"] = (
                "local_minicheck_nli" if local_reviewer is not None else "cpu_max_deterministic_nli"
            )
            result.setdefault("reasoning_trace", []).append(
                self.log_action(
                    "cpu_max_fact_check_completed",
                    {
                        "label": result["fact_check_label"],
                        "verification_status": result.get("verification_status"),
                        "local_nli_enabled": local_reviewer is not None,
                    },
                )
            )
            return result
        refusal = review_abstention(state)
        if refusal is not None:
            return refusal

        # Even when a local HuggingFace NLI classifier is loaded, run deterministic semantic/math/derived guards
        det_review = review_claims(state)
        det_by_text = {
            (c.get("claim_text") or c.get("text") or ""): c
            for c in (det_review.get("verified_claims") or []) + (det_review.get("rejected_claims") or [])
            if isinstance(c, dict)
        }

        original_text = [str(u.get("text") or "") for u in (source_units or retrieved_docs)]
        ev_texts = [e["quote"] for e in evidence_spans if isinstance(e, dict) and e.get("quote")
                    and any(e["quote"] in text for text in original_text)]
        all_sources = list(retrieved_docs) + [c for c in seen_chunks if c not in retrieved_docs]
        unit_texts = [u.get("text", "") for u in source_units if isinstance(u, dict)]
        context_corpus = " ".join([d.get("text", "") for d in all_sources] + ev_texts + unit_texts)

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

        verified_claims = []
        rejected_claims = []
        evidence_gaps = []
        statuses = []

        for c_text in claims_to_check:
            det_hit = det_by_text.get(c_text)
            if det_hit and det_hit.get("claim_type") == "derived_claim" and str(det_hit.get("status")).upper() == "SUPPORT":
                verified_claims.append(det_hit)
                statuses.append("support")
                continue
            if det_hit and str(det_hit.get("status")).upper() == "CONTRADICT":
                rejected_claims.append({**det_hit, "status": "contradict"})
                evidence_gaps.append(EvidenceGap(missing_aspect=c_text[:120], suggested_query=c_text).to_dict())
                statuses.append("contradict")
                continue

            nums_ok, num_reason = verify_numbers_in_claim(c_text, context_corpus)
            dates_ok, date_reason = verify_dates_in_claim(c_text, context_corpus)

            eval_res = self.judge.judge_claim(c_text, ev_texts, context_corpus)
            eval_res["claim"] = c_text
            eval_res["text"] = c_text
            status = eval_res["status"]

            if not nums_ok:
                status = "not_enough_info"
                eval_res["rationale"] = f"Cảnh báo số liệu: {num_reason}"
            elif not dates_ok:
                status = "not_enough_info"
                eval_res["rationale"] = f"Cảnh báo mốc thời gian: {date_reason}"

            eval_res["status"] = status
            statuses.append(status)
            if status == "support":
                verified_claims.append(eval_res)
            else:
                rejected_claims.append(eval_res)
                evidence_gaps.append(EvidenceGap(missing_aspect=c_text[:120], suggested_query=c_text).to_dict())

        consensus_label = "support" if verified_claims and not rejected_claims else "not_enough_info"
        if "contradict" in statuses:
            consensus_label = "contradict"

        contradicted_cnt = sum(1 for r in rejected_claims if str(r.get("status") or "").lower() == "contradict")
        insufficient_cnt = len(rejected_claims) - contradicted_cnt
        caveats = collect_extraction_caveats(verified_claims, source_units or retrieved_docs, evidence_spans)
        v_status, v_summary = resolve_verification_status(
            supported_count=len(verified_claims),
            contradicted_count=contradicted_cnt,
            insufficient_count=insufficient_cnt,
            evidence_gap_count=len(evidence_gaps),
            fact_check_label=consensus_label,
            answer_status=state.get("answer_status"),
            critic_action=state.get("critic_action"),
            extraction_caveats=caveats,
        )

        trace = self.log_action(
            "cpu_max_fact_check_completed",
            {
                "verified_count": len(verified_claims),
                "rejected_count": len(rejected_claims),
                "consensus_label": consensus_label,
                "verification_status": v_status.value,
            },
        )

        return {
            "verified_claims": verified_claims,
            "rejected_claims": rejected_claims,
            "evidence_gaps": evidence_gaps,
            "fact_check_label": consensus_label,
            "verification_status": v_status.value,
            "verification_summary": v_summary,
            "reasoning_trace": [trace],
        }
