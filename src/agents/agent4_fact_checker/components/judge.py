import re
from typing import Optional, Any
from core.claim_semantics import check_math_and_domain_consistency, check_sentence_entailment_guards
from utils.logger import logger


class FactCheckJudge:
    """
    Trọng tài kiểm chứng sự thật khoa học (Scientific NLI Judge).
    So khớp cặp Premise (Evidence / Context) và Hypothesis (Claim) để đưa ra phán quyết:
    - "support": Khẳng định được chứng minh đầy đủ.
    - "contradict": Khẳng định mâu thuẫn hoặc phủ định tài liệu nguồn.
    - "not_enough_info": Tài liệu nguồn không đủ dữ kiện chứng minh.
    
    Cung cấp siêu dữ liệu chi tiết (matched_keywords, justification_sentence) phục vụ Writer Agent.
    """

    # Bảng từ điển ánh xạ thuật ngữ song ngữ (Anh - Việt) chuyên ngành Khoa học máy tính & AI
    BILINGUAL_MAP = {
        "giảm": ["reduce", "reduces", "reduction", "reducing", "decrease", "decreases", "lower", "drop"],
        "tăng": ["increase", "increases", "increasing", "boost", "higher", "raise"],
        "tham số": ["parameter", "parameters"],
        "huấn luyện": ["train", "training", "trainable", "trained", "fine-tuning", "finetune"],
        "đóng băng": ["freeze", "freezes", "frozen", "freezing"],
        "trọng số": ["weight", "weights"],
        "mô hình": ["model", "models"],
        "ngôn ngữ": ["language", "languages"],
        "lớn": ["large"],
        "áp dụng": ["apply", "applies", "applied", "application"],
        "thành công": ["successful", "successfully", "achieve"],
        "chi phí": ["cost", "costs", "requirement", "requirements", "overhead"],
        "bộ nhớ": ["memory", "vram"],
        "độ trễ": ["latency", "delay", "inference time"],
        "phân rã": ["decomposition", "decompose", "factorization"],
        "hạng thấp": ["low-rank", "low rank", "rank"],
        "chú ý": ["attention", "self-attention", "cross-attention"],
        "độ chính xác": ["accuracy", "performance", "score", "bleu"],
    }

    AI_CORE_ENTITIES = {
        "lora", "qlora", "transformer", "bert", "roberta", "deberta",
        "gpt", "gpt-3", "gpt-4", "resnet", "dpo", "attention", "adam",
        "scibert", "rag", "react", "bleu", "glue", "vram", "gpu"
    }

    NEGATION_WORDS_VN = {"không", "không thể", "chưa", "chẳng", "không có", "sai", "bác bỏ", "vô hiệu", "thất bại"}
    NEGATION_WORDS_EN = {
        "not", "never", "cannot", "no", "hardly", "fail", "fails", "failed",
        "unable", "dispense", "false", "untrue", "incorrect", "neither", "nor",
        "without", "lack", "lacks", "ineffective", "refute", "refutes",
    }

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        self.classifier = None
        self._init_classifier()

    def _init_classifier(self):
        """Khởi tạo transformer pipeline nếu model_path tồn tại."""
        if self.model_path:
            try:
                from transformers import pipeline
                self.classifier = pipeline(
                    "text-classification",
                    model=self.model_path,
                    device=self.device,
                    top_k=None
                )
                logger.info(f"[FactCheckJudge] Đã nạp thành công mô hình NLI từ: {self.model_path}")
            except Exception as e:
                logger.warning(f"[FactCheckJudge] Không thể nạp mô hình từ {self.model_path} ({e}). Sử dụng Heuristic Judge.")
                self.classifier = None

    def judge_claim(
        self,
        claim: str,
        evidence_spans: list[str],
        context: str = ""
    ) -> dict[str, Any]:
        """
        Đánh giá một claim cụ thể dựa trên evidence_spans hoặc full context.
        Trả về: {status, confidence, evidence, matched_keywords, reason}
        """
        if not claim or not claim.strip():
            return {
                "status": "not_enough_info",
                "confidence": 1.0,
                "evidence": "",
                "matched_keywords": [],
                "reason": "Luận điểm rỗng."
            }

        # Nếu có mô hình transformer đã load
        if self.classifier is not None:
            return self._predict_with_model(claim, evidence_spans, context)

        # Mặc định: Dùng Heuristic NLI Judge (bilingual, robust, offline)
        return self._heuristic_judge(claim, evidence_spans, context)

    def _predict_with_model(self, claim: str, evidence_spans: list[str], context: str) -> dict[str, Any]:
        """
        Dự đoán qua mô hình Transformer với cơ chế Multi-span Aggregation.
        """
        spans_to_test = [s.strip() for s in evidence_spans if s.strip()]
        if not spans_to_test and context:
            spans_to_test = [s.strip() for s in re.split(r"[.?!]\s+", context) if len(s.strip()) > 20][:5]

        if not spans_to_test:
            return {
                "status": "not_enough_info",
                "confidence": 0.95,
                "evidence": "Không có chứng cứ tương ứng.",
                "matched_keywords": [],
                "reason": "Thiếu hoàn toàn chứng cứ."
            }

        results = []
        for span in spans_to_test:
            # Truyền dict để pipeline tự tokenize đúng cặp NLI với [CLS] premise [SEP] hypothesis [SEP]
            truncated_span = span[:384]
            try:
                raw_out = self.classifier({"text": truncated_span, "text_pair": claim})
                if isinstance(raw_out, list):
                    scores_list = raw_out[0] if (raw_out and isinstance(raw_out[0], list)) else raw_out
                else:
                    scores_list = [raw_out]
                label_scores = {
                    (r["label"].lower() if isinstance(r, dict) else str(r)): (r.get("score", 0.5) if isinstance(r, dict) else 0.5)
                    for r in scores_list
                }
                top_label = max(label_scores, key=label_scores.get)

                if top_label in {"entailment", "support", "supported"}:
                    status = "support"
                elif top_label in {"contradiction", "contradict", "refuted"}:
                    status = "contradict"
                else:
                    status = "not_enough_info"

                results.append({
                    "status": status,
                    "confidence": round(label_scores[top_label], 3),
                    "evidence": span,
                    "matched_keywords": list(set(re.findall(r"\w+", claim.lower())).intersection(set(re.findall(r"\w+", span.lower())))),
                    "reason": f"Dự đoán bởi mô hình {self.model_path} ({top_label})."
                })
            except Exception as e:
                logger.warning(f"[FactCheckJudge] Lỗi khi infer transformer: {e}")
                return self._heuristic_judge(claim, evidence_spans, context)

        # Ưu tiên phán quyết:
        # 1. Nếu bất kỳ span nào chỉ ra CONTRADICT -> gán contradict
        contradict_results = [r for r in results if r["status"] == "contradict"]
        if contradict_results:
            return max(contradict_results, key=lambda x: x["confidence"])

        # 2. Nếu có span SUPPORT -> lấy span có confidence cao nhất
        support_results = [r for r in results if r["status"] == "support"]
        if support_results:
            return max(support_results, key=lambda x: x["confidence"])

        # 3. Ngược lại -> NOT_ENOUGH_INFO
        return results[0] if results else {
            "status": "not_enough_info",
            "confidence": 0.85,
            "evidence": "",
            "matched_keywords": [],
            "reason": "Không có span nào đủ thông tin chứng minh."
        }

    def _extract_and_expand_tokens(self, text: str) -> tuple[set[str], set[str], bool, set[str]]:
        """
        Trích xuất tokens, chuẩn hóa số liệu, phát hiện phủ định và nhận diện thực thể AI.
        Trả về (expanded_tokens, normalized_numbers, has_negation, matched_entities).
        """
        clean_text = text.lower()
        # Strip citation brackets [1], [2], [1, 2] and bullet markers 1., 2., 1) so they are not treated as quantitative metrics
        sanitized_for_nums = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", " ", clean_text)
        sanitized_for_nums = re.sub(r"^\s*\d+[\.\)]\s*", " ", sanitized_for_nums)
        sanitized_for_nums = re.sub(r"\b(?:mục|phần|bước|trang|slide|figure|table|bảng|hình)\s+\d+\b", " ", sanitized_for_nums, flags=re.I)
        raw_numbers = re.findall(r"\b\d+(?:[,\.]\d+)?\b", sanitized_for_nums)
        normalized_numbers = set()
        for n in raw_numbers:
            clean_n = n.replace(",", ".") if "," in n and "." not in n else n.replace(",", "")
            try:
                val = float(clean_n)
                normalized_numbers.add(f"{val:.4f}".rstrip("0").rstrip("."))
            except ValueError:
                normalized_numbers.add(n)

        masked_text = re.sub(r"\b(không\s+(?:khí|gian|hàng|lực|phận|độ|chỉ\s+định|cần)|chân\s+không|chưa\s+cấu\s+hình|nếu\s+không|khi\s+chưa|mà\s+không)\b", " ", clean_text)
        words = set(re.findall(r"\w+", masked_text))
        has_neg = bool(words.intersection(self.NEGATION_WORDS_VN) or words.intersection(self.NEGATION_WORDS_EN))
        entities = words.intersection(self.AI_CORE_ENTITIES)

        expanded_words = set(words)
        for vn_key, en_list in self.BILINGUAL_MAP.items():
            if vn_key in clean_text:
                expanded_words.update(en_list)
            for en_word in en_list:
                if en_word in words:
                    expanded_words.add(vn_key)
                    expanded_words.update(en_list)

        return expanded_words, normalized_numbers, has_neg, entities

    def _heuristic_judge(self, claim: str, evidence_spans: list[str], context: str) -> dict[str, Any]:
        """
        Thuật toán Heuristic NLI chuyên sâu cho các bài báo khoa học máy tính và AI.
        """
        combined_evidence = " ".join(evidence_spans) if evidence_spans else context
        if not combined_evidence or not combined_evidence.strip():
            return {
                "status": "not_enough_info",
                "confidence": 0.95,
                "evidence": "Không có tài liệu hoặc chứng cứ trích dẫn.",
                "matched_keywords": [],
                "reason": "Thiếu hoàn toàn bằng chứng trích dẫn."
            }

        claim_tokens, claim_nums, claim_neg, claim_ents = self._extract_and_expand_tokens(claim)

        target_pool = evidence_spans if evidence_spans else [s.strip() for s in re.split(r"[.?!]\s+", context) if s.strip()]
        full_corpus_raw = " ".join([context] + list(evidence_spans))

        # Sentence-level polarity, conditional framing, quantifier, directed-relation & math guards
        sem_ok, sem_verdict, sem_reason = check_sentence_entailment_guards(claim, full_corpus_raw)
        if not sem_ok:
            return {
                "status": "contradict" if sem_verdict == "CONTRADICT" else "not_enough_info",
                "confidence": 0.95,
                "evidence": full_corpus_raw[:300],
                "matched_keywords": [],
                "reason": f"Vi phạm kiểm chứng ngữ nghĩa câu nguồn: {sem_reason}",
            }
        math_ok, math_reason = check_math_and_domain_consistency(claim, full_corpus_raw)
        if not math_ok:
            return {
                "status": "contradict",
                "confidence": 0.95,
                "evidence": full_corpus_raw[:300],
                "matched_keywords": [],
                "reason": f"Sai lệch biểu thức toán học / miền xác định: {math_reason}",
            }

        # Exact substring shortcut ONLY after enclosing-sentence negation/conditional/math guards pass
        norm_claim = claim.strip().lower().rstrip(".,;:")
        if norm_claim and len(norm_claim) >= 15:
            full_corpus = full_corpus_raw.lower()
            if norm_claim in full_corpus:
                return {
                    "status": "support",
                    "confidence": 1.0,
                    "evidence": norm_claim,
                    "matched_keywords": list(claim_tokens),
                    "reason": "Luận điểm trích xuất trực tiếp từ văn bản nguồn (Exact Substring Match).",
                }

        best_span = ""
        best_score = 0.0
        best_overlap_count = 0
        best_ev_neg = False
        best_ev_nums = set()
        best_matched_kws = []

        for span in target_pool:
            ev_tokens, ev_nums, ev_neg, ev_ents = self._extract_and_expand_tokens(span)
            
            overlap_set = claim_tokens.intersection(ev_tokens)
            token_overlap = len(overlap_set)
            score = token_overlap / max(len(claim_tokens), 1)

            # Thưởng điểm số liệu
            common_nums = claim_nums.intersection(ev_nums)
            if common_nums:
                score += 0.35

            # Thưởng điểm thực thể AI cốt lõi (LoRA, Transformer...)
            if claim_ents.intersection(ev_ents):
                score += 0.25

            if score > best_score:
                best_score = score
                best_overlap_count = token_overlap
                best_span = span
                best_ev_neg = ev_neg
                best_ev_nums = ev_nums
                best_matched_kws = list(overlap_set)

        # 1. Phát hiện CONTRADICT
        # TH A: Xung đột số liệu cụ thể (chỉ khi có xung đột trực tiếp trên cùng chỉ số định lượng)
        # Nếu claim_nums khác best_ev_nums nhưng cùng chủ đề, xem là not_enough_info thay vì contradict để tránh loop retry sai lệch.
        if claim_nums and best_ev_nums and (best_score >= 0.35 and best_overlap_count >= 4):
            # Check if there is an explicit metric conflict (e.g., both contain %, ms, gb, point, etc.)
            has_metric_symbol = any(m in claim.lower() for m in ["%", "point", "ms", "s", "node", "gb", "mb", "bước"])
            if has_metric_symbol and not claim_nums.intersection(best_ev_nums):
                return {
                    "status": "contradict",
                    "confidence": 0.85,
                    "evidence": best_span,
                    "matched_keywords": best_matched_kws,
                    "reason": f"Xung đột số liệu định lượng: claim chứa {list(claim_nums)} nhưng evidence có {list(best_ev_nums)}."
                }

        # TH B: Chia sẻ cùng chủ đề nhưng mâu thuẫn phủ định trực tiếp (kể cả khi trùng số liệu định lượng!)
        if (best_score >= 0.18 or best_overlap_count >= 2) and (claim_neg != best_ev_neg):
            return {
                "status": "contradict",
                "confidence": 0.88,
                "evidence": best_span,
                "matched_keywords": best_matched_kws,
                "reason": "Mâu thuẫn khẳng định/phủ định giữa luận điểm và chứng cứ."
            }

        # 2. Phán quyết SUPPORT
        if best_score >= 0.25 or (claim_nums and claim_nums.intersection(best_ev_nums) and best_score >= 0.18):
            return {
                "status": "support",
                "confidence": min(0.98, round(best_score + 0.2, 2)),
                "evidence": best_span,
                "matched_keywords": best_matched_kws,
                "reason": "Khớp thực thể và ngữ nghĩa khoa học với tài liệu nguồn."
            }

        # 3. Phán quyết NOT_ENOUGH_INFO
        return {
            "status": "not_enough_info",
            "confidence": 0.85,
            "evidence": best_span if best_score > 0.15 else "Không tìm thấy chứng cứ tương ứng.",
            "matched_keywords": best_matched_kws,
            "reason": "Độ tương đồng ngữ nghĩa dưới ngưỡng xác thực."
        }
