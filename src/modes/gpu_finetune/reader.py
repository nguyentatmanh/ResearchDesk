"""
GPU Finetune Mode - Agentic Reader Agent (7-Model SOTA Pipeline).
Leverages Remote GPU Worker powered by:
  - Fine-Tuned LayoutLMv3 Base (02_agent2_reader):
    Predicts 11 2D Layout Classes (Title, Text, Table, Figure, Equation, Header, Footer, Caption, List, Metadata, Footnote)
    to perform high-fidelity structural parsing of scientific papers.
  - Generates verified SourceUnits with exact page_no, offsets, and extracted Markdown tables.
"""

from __future__ import annotations

import base64
import os
import re
from typing import Any

from agents.agent2_reader.tools.pdf_parser import parse_pdf_document
from agents.agent2_reader.tools.reader_pipeline import (
    build_coverage_report,
    build_pages_by_pdf,
    build_source_units_from_docs,
    collect_unique_pdf_paths,
    evaluate_reader_table_completeness,
    find_uncovered_pdf_paths,
    ingest_pdf_fallbacks,
    merge_or_append_unit,
    merge_reader_document_schema,
    resolve_canonical_doc_id,
)
from core.base_agent import BaseAgent
from core.config import is_modal_serverless_url
from core.pdf_ingest import is_parser_error_text
from core.state import AgentState, SourceUnit
from core.tools import extract_table_or_equations_tool, load_or_parse_selected_pdf
from utils.llm_client import llm_client


class GPUFinetuneReaderAgent(BaseAgent):
    """Reader Agent using Fine-Tuned LayoutLMv3 2D Layout Parser."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUFinetuneReaderAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        pdf_path = state.get("pdf_path")
        pdf_paths = collect_unique_pdf_paths(pdf_path, state.get("pdf_paths"))
        retrieved_docs = state.get("retrieved_docs", []) or []

        self.logger.info(
            f"[GPU Finetune Reader] Building SourceUnits from {len(retrieved_docs)} chunks "
            f"(pdf_count={len(pdf_paths)})"
        )

        ordered_units, by_hash, pages_covered, merged_dups, curr_offset = build_source_units_from_docs(
            retrieved_docs,
            limit=max(12, len(pdf_paths) * 3) if pdf_paths else 12,
            deduplicate=True,
            required_pdf_paths=pdf_paths,
        )
        document_schema: dict[str, Any] = {}
        failed_pdfs: list[dict[str, str]] = []
        doc_statuses = [
            dict(item)
            for item in (((state.get("document_schema") or {}).get("retrieval_scope") or {}).get("doc_statuses") or [])
            if isinstance(item, dict)
        ]

        uncovered_pdfs = find_uncovered_pdf_paths(
            pdf_paths,
            ordered_units,
            document_scope=state.get("document_scope"),
        )
        if uncovered_pdfs:
            failed_pdfs, extra_merged, curr_offset = ingest_pdf_fallbacks(
                uncovered_pdfs,
                ordered_units=ordered_units,
                units_by_content_hash=by_hash,
                pages_covered=pages_covered,
                curr_offset=curr_offset,
                chunk_loader=load_or_parse_selected_pdf,
                max_units_per_pdf=10,
                deduplicate=True,
                doc_statuses=doc_statuses,
            )
            merged_dups += extra_merged

        # 2. LayoutLMv3 / 2D Document Layout Analysis scoped strictly per-PDF (never mix pages or doc_id across PDFs)
        extracted_tables: list[tuple[str, str, int, str, list[float] | None, str, float]] = []
        pages_by_pdf = build_pages_by_pdf(
            ordered_units,
            pdf_paths,
            document_scope=state.get("document_scope"),
        )
        remaining_page_budget = 6
        for target_pdf in pdf_paths:
            if remaining_page_budget <= 0:
                break
            if not target_pdf or not os.path.exists(target_pdf):
                continue
            doc_pages = pages_by_pdf.get(target_pdf, [])[: min(3, remaining_page_budget)]
            if not doc_pages:
                continue
            remaining_page_budget -= len(doc_pages)
            target_doc_id = resolve_canonical_doc_id(
                target_pdf,
                ordered_units,
                pdf_paths=pdf_paths,
                document_scope=state.get("document_scope"),
            )
            doc_extracted_count = 0

            remote_url = (self.settings.REMOTE_INFERENCE_URL or "").strip()
            skip_modal_layout_stub = (
                is_modal_serverless_url(remote_url)
                and not bool(getattr(self.settings, "MODAL_REMOTE_LAYOUT_ENABLED", False))
            )
            if remote_url and not skip_modal_layout_stub:
                try:
                    import fitz

                    images_payload: list[dict[str, Any]] = []
                    try:
                        with fitz.open(target_pdf) as doc:
                            for p_no in doc_pages:
                                if 1 <= p_no <= len(doc):
                                    pg = doc[p_no - 1]
                                    scale = min(1.5, 1200.0 / max(pg.rect.width, pg.rect.height, 1.0))
                                    png_b = pg.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes("png")
                                    images_payload.append({
                                        "page_no": p_no,
                                        "kind": "full_page",
                                        "image_b64": base64.b64encode(png_b).decode("ascii"),
                                    })
                    except Exception:
                        images_payload = []

                    req_kwargs: dict[str, Any] = {
                        "json": {
                            "pdf_path": os.path.basename(target_pdf),
                            "pages": list(doc_pages),
                            "images": images_payload,
                            "include_full_page_context": True,
                        },
                        "timeout": float(self.settings.REMOTE_TIMEOUT_SECONDS) * 2,
                    }
                    worker_headers = llm_client._worker_headers()
                    if worker_headers:
                        req_kwargs["headers"] = worker_headers
                    layout_resp = llm_client.http_client.post(
                        f"{self.settings.REMOTE_INFERENCE_URL.rstrip('/')}/api/reader/layout",
                        **req_kwargs,
                    )
                    if layout_resp.status_code == 200:
                        layout_data = layout_resp.json()
                        allowed_page_set = set(doc_pages)
                        for entry in layout_data.get("extracted_tables", []):
                            if not isinstance(entry, dict):
                                continue
                            page = entry.get("page_no")
                            table = entry.get("text")
                            tbbox = entry.get("bbox") if isinstance(entry.get("bbox"), list) else None
                            if (
                                type(page) is int
                                and page in allowed_page_set
                                and isinstance(table, str)
                                and table.strip()
                                and not is_parser_error_text(table)
                            ):
                                extracted_tables.append((
                                    target_pdf,
                                    target_doc_id,
                                    page,
                                    table.strip(),
                                    tbbox,
                                    "table_layoutlmv3",
                                    float(entry.get("confidence", 0.92)),
                                ))
                                doc_extracted_count += 1
                        if isinstance(layout_data.get("document_schema"), dict):
                            document_schema.update(layout_data["document_schema"])
                        if isinstance(layout_data.get("regions"), list):
                            existing_regions = list(document_schema.get("layout_regions") or [])
                            existing_regions.extend(layout_data["regions"])
                            document_schema["layout_regions"] = existing_regions
                        self.logger.info(
                            f"[GPU Finetune Reader] Layout worker parsed {doc_extracted_count} tables/structures for '{target_doc_id}'."
                        )
                except Exception as e:
                    self.logger.debug(f"[GPU Finetune Reader] Remote layout worker skipped ({e}), falling back to local extractor.")

            if doc_extracted_count == 0:
                for p in doc_pages[:2]:
                    tbl = extract_table_or_equations_tool(target_pdf, p)
                    if tbl and not is_parser_error_text(tbl):
                        extracted_tables.append((
                            target_pdf,
                            target_doc_id,
                            p,
                            tbl.strip(),
                            None,
                            "table_tool_fallback",
                            0.84,
                        ))
                        doc_extracted_count += 1

        # 3. Augment source units with per-PDF extracted tables (strictly matching doc_id <-> source_path)
        per_pdf_added: dict[str, int] = {}
        for t_idx, (t_pdf, t_doc_id, page, tbl_str, tbbox, t_method, t_conf) in enumerate(extracted_tables):
            if is_parser_error_text(tbl_str):
                continue
            if per_pdf_added.get(t_pdf, 0) >= 2:
                continue
            per_pdf_added[t_pdf] = per_pdf_added.get(t_pdf, 0) + 1
            t_unit = SourceUnit(
                id=f"table_layoutlmv3_{t_doc_id}_p{page}_{t_idx + 1}",
                text=tbl_str,
                doc_id=t_doc_id,
                page_no=page,
                bbox=tbbox,
                character_offset=curr_offset,
                unit_type="table",
                source_path=t_pdf,
                extraction_method=t_method,
                confidence=t_conf,
            )
            curr_offset += len(t_unit.text) + 1
            if merge_or_append_unit(t_unit, by_hash, ordered_units):
                merged_dups += 1

        source_units = [u.to_dict() for u in ordered_units]
        reader_decision, unresolved_tables = evaluate_reader_table_completeness(state, source_units)
        coverage_report = build_coverage_report(
            pdf_paths,
            ordered_units,
            failed_pdfs,
            doc_statuses=doc_statuses,
            document_scope=state.get("document_scope"),
            query=str(state.get("resolved_query") or state.get("query") or ""),
            required_entities=state.get("required_entities"),
            sub_queries=state.get("sub_queries"),
        )
        document_schema["unresolved_table_references"] = unresolved_tables
        document_schema["failed_pdfs"] = failed_pdfs
        document_schema = merge_reader_document_schema(state, document_schema, coverage_report)

        trace = self.log_action(
            "gpu_finetune_reader_completed",
            {
                "units_count": len(source_units),
                "pages_covered": list(pages_covered),
                "tables_count": len(extracted_tables),
                "dedup_merged_count": merged_dups,
                "failed_pdf_count": len(failed_pdfs),
                "failed_pdfs": failed_pdfs,
                "document_coverage": coverage_report["document_coverage"],
                "evidence_coverage": coverage_report["evidence_coverage"],
                "proposed_handoff": reader_decision.action if reader_decision else None,
                "unresolved_table_references": unresolved_tables,
            },
        )

        result: dict[str, Any] = {
            "source_units": source_units,
            "document_schema": document_schema,
            "extracted_tables": extracted_tables,
            "reasoning_trace": [trace],
        }
        if reader_decision is not None:
            result["agent_decision"] = reader_decision
        return result
