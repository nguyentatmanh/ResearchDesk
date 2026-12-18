"""
Hybrid Mode - Adaptive Reader Agent (L4 SOTA Hierarchy).
Prioritizes:
  1. Priority 1 (Cao nhất): GPU Finetune LayoutLMv3 Base 2D Document Layout Analysis (Tables & Equations)
  2. Priority 2: High-Speed Local C-Engine PyMuPDF SourceUnit & Markdown Extractor (100% offline)
  3. Priority 3 (Cuối cùng): Gemini Multimodal Vision Reader Fallback
"""

from __future__ import annotations

from typing import Any
from core.base_agent import BaseAgent
from core.state import AgentState
from modes.cpu_max.reader import CPUMaxReaderAgent
from modes.gpu_finetune.reader import GPUFinetuneReaderAgent
from modes.gemini.reader import GeminiReaderAgent
from utils.local_vulkan_setup import probe_all_capabilities


class HybridReaderAgent(BaseAgent):
    """Flagship Hybrid Reader: LayoutLMv3 First -> PyMuPDF Local -> Gemini Multimodal Fallback."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="HybridReaderAgent", max_internal_retry=max_internal_retry)
        self._gpu_finetune_reader = GPUFinetuneReaderAgent(max_internal_retry=max_internal_retry)
        self._cpu_max_reader = CPUMaxReaderAgent(max_internal_retry=max_internal_retry)
        self._gemini_reader = GeminiReaderAgent(max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        caps = probe_all_capabilities()

        # Priority 1: GPU Finetune LayoutLMv3 Base if online
        if caps.get("gpu_finetune", {}).get("online"):
            try:
                res = self._gpu_finetune_reader.run_in_mode(state, "gpu_finetune")
                if res.get("source_units"):
                    return self._recover_unresolved_tables_with_vision(state, res, caps)
            except Exception as e:
                self.logger.warning(f"[Hybrid Reader] GPU Finetune LayoutLMv3 failed ({e}), cascading...")

        # Priority 2: High-Speed Local C-Engine PyMuPDF
        try:
            res = self._cpu_max_reader.run_in_mode(state, "cpu_max")
            if res.get("source_units"):
                return self._recover_unresolved_tables_with_vision(state, res, caps)
        except Exception as e:
            self.logger.warning(f"[Hybrid Reader] Local PyMuPDF failed ({e}), cascading to Gemini...")

        # Priority 3 (Cuối cùng): Gemini Vision Reader API (only if permitted by ProviderRouter policy)
        from core.provider_router import is_gemini_permitted

        if caps.get("gemini", {}).get("online") and is_gemini_permitted("hybrid", role="reader"):
            try:
                return self._gemini_reader.run_in_mode(state, "gemini")
            except Exception as e:
                self.logger.warning(f"[Hybrid Reader] Gemini Reader fallback failed: {e}")

        # Emergency local fallback
        return self._cpu_max_reader.run_in_mode(state, "cpu_max")

    def _recover_unresolved_tables_with_vision(
        self,
        state: AgentState,
        res: dict[str, Any],
        caps: dict[str, Any],
    ) -> dict[str, Any]:
        """Selectively invoke Gemini Vision ONLY when PyMuPDF CPU left referenced tables unresolved."""
        schema = res.get("document_schema") if isinstance(res.get("document_schema"), dict) else {}
        unresolved = schema.get("unresolved_table_references") or []
        if not unresolved or not caps.get("gemini", {}).get("online"):
            return res

        from core.provider_router import is_gemini_permitted

        if not is_gemini_permitted("hybrid", role="reader"):
            return res

        try:
            import os
            import fitz
            from agents.agent2_reader.tools.reader_pipeline import (
                collect_unique_pdf_paths,
                evaluate_reader_table_completeness,
                resolve_canonical_doc_id,
            )
            from core.figure_reader import read_table_vision
            from core.state import SourceUnit

            query = str(state.get("resolved_query") or state.get("query") or "")
            source_units = list(res.get("source_units") or [])
            pdf_paths = collect_unique_pdf_paths(state.get("pdf_path"), state.get("pdf_paths"))
            if not pdf_paths:
                return res

            # Prioritize pages that mention Table/Bảng in retrieved SourceUnits, capped at 2 pages total
            target_pages: list[tuple[str, str, int]] = []
            seen_targets: set[tuple[str, int]] = set()
            for u in source_units:
                if not isinstance(u, dict):
                    continue
                sp = str(u.get("source_path") or "")
                pno = u.get("page_no")
                txt = str(u.get("text") or "")
                if sp and os.path.exists(sp) and isinstance(pno, int) and pno >= 1:
                    if ("table" in txt.lower() or "bảng" in txt.lower()) and (sp, pno) not in seen_targets:
                        seen_targets.add((sp, pno))
                        did = str(u.get("doc_id") or resolve_canonical_doc_id(sp, [], pdf_paths=pdf_paths, document_scope=state.get("document_scope")))
                        target_pages.append((sp, did, pno))
            if not target_pages:
                for u in source_units:
                    if not isinstance(u, dict):
                        continue
                    sp = str(u.get("source_path") or "")
                    pno = u.get("page_no")
                    if sp and os.path.exists(sp) and isinstance(pno, int) and pno >= 1 and (sp, pno) not in seen_targets:
                        seen_targets.add((sp, pno))
                        did = str(u.get("doc_id") or resolve_canonical_doc_id(sp, [], pdf_paths=pdf_paths, document_scope=state.get("document_scope")))
                        target_pages.append((sp, did, pno))
                        if len(target_pages) >= 2:
                            break

            added = 0
            curr_offset = sum(len(str(u.get("text") or "")) + 1 for u in source_units if isinstance(u, dict))
            for sp, did, pno in target_pages[:2]:
                try:
                    with fitz.open(sp) as doc:
                        if not (1 <= pno <= len(doc)):
                            continue
                        pg = doc[pno - 1]
                        scale = min(1.6, 1400.0 / max(pg.rect.width, pg.rect.height, 1.0))
                        png_bytes = pg.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes("png")
                except Exception:
                    continue

                vision_tables = read_table_vision(png_bytes, query, mode="hybrid")
                for t_idx, item in enumerate(vision_tables[:2]):
                    md = str(item.get("markdown") or "").strip()
                    if "|" not in md or len(md) < 24:
                        continue
                    caption = str(item.get("caption") or "").strip()
                    full_txt = f"{caption}\n{md}".strip() if caption and caption.lower() not in md.lower() else md
                    unit = SourceUnit(
                        id=f"table_vision_{did}_p{pno}_{t_idx + 1}",
                        text=full_txt,
                        doc_id=did,
                        page_no=pno,
                        bbox=None,
                        character_offset=curr_offset,
                        unit_type="table",
                        source_path=sp,
                        extraction_method="table_vision_gemini",
                        confidence=0.92,
                    ).to_dict()
                    source_units.append(unit)
                    curr_offset += len(full_txt) + 1
                    added += 1

            if added > 0:
                res["source_units"] = source_units
                new_dec, new_unresolved = evaluate_reader_table_completeness(state, source_units)
                schema = dict(schema)
                schema["unresolved_table_references"] = new_unresolved
                schema["vision_tables_recovered"] = added
                res["document_schema"] = schema
                if new_dec is None:
                    res.pop("agent_decision", None)
                else:
                    res["agent_decision"] = new_dec
                self.logger.info(
                    "[Hybrid Reader] Selective Gemini Vision recovered %d table(s) (remaining unresolved=%d).",
                    added,
                    len(new_unresolved),
                )
        except Exception as exc:
            self.logger.debug("[Hybrid Reader] Selective Vision table recovery skipped: %s", exc)
        return res
