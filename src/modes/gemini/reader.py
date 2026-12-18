"""
Gemini Mode - Agentic Reader Agent (L3-L4).
Converts ranked retrieved chunks into SourceUnits and extracts structured Markdown tables
from top hit PDF pages when numeric or comparative analysis is needed.
"""

from __future__ import annotations

import os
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
from core.pdf_ingest import is_parser_error_text
from core.state import AgentState, SourceUnit
from core.tools import extract_table_or_equations_tool, load_or_parse_selected_pdf


class GeminiReaderAgent(BaseAgent):
    """Reader Agent for Gemini Mode: Ranked SourceUnit builder + Table Extractor."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GeminiReaderAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        pdf_path = state.get("pdf_path")
        pdf_paths = collect_unique_pdf_paths(pdf_path, state.get("pdf_paths"))
        retrieved_docs = state.get("retrieved_docs", []) or []

        self.logger.info(
            f"[Gemini Reader] Parsing pdf_count={len(pdf_paths)}, retrieved={len(retrieved_docs)}"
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

        # 2. Extract Markdown tables strictly from each PDF's own hit pages
        pages_by_pdf = build_pages_by_pdf(
            ordered_units,
            pdf_paths,
            document_scope=state.get("document_scope"),
        )
        for p_path in pdf_paths:
            if p_path and os.path.exists(str(p_path)):
                doc_pages = pages_by_pdf.get(str(p_path), [])[:3]
                if not doc_pages:
                    continue
                doc_id = resolve_canonical_doc_id(
                    str(p_path),
                    ordered_units,
                    pdf_paths=pdf_paths,
                    document_scope=state.get("document_scope"),
                )
                for p_no in doc_pages:
                    try:
                        table_md = extract_table_or_equations_tool(p_path, p_no)
                    except Exception:
                        table_md = ""
                    if (
                        table_md
                        and not is_parser_error_text(table_md)
                        and "|" in table_md
                        and ("Bảng" in table_md or "Table" in table_md or "|---" in table_md or "| ---" in table_md)
                    ):
                        unit = SourceUnit(
                            id=f"{doc_id}_p{p_no}_table",
                            text=table_md,
                            doc_id=doc_id,
                            page_no=p_no,
                            character_offset=curr_offset,
                            unit_type="table",
                            source_path=str(p_path),
                            extraction_method="table_tool_fallback",
                            confidence=0.84,
                        )
                        if merge_or_append_unit(unit, by_hash, ordered_units):
                            merged_dups += 1
                        curr_offset += len(table_md) + 1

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
                max_units_per_pdf=8,
                deduplicate=True,
                doc_statuses=doc_statuses,
            )
            merged_dups += extra_merged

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

        if not document_schema:
            document_schema = {
                "doc_id": source_units[0]["doc_id"] if source_units else "unknown",
                "pages_covered": sorted(list(pages_covered)),
                "total_units": len(source_units),
                "failed_pdfs": failed_pdfs,
                "dedup_merged_count": merged_dups,
            }
        document_schema["unresolved_table_references"] = unresolved_tables
        document_schema = merge_reader_document_schema(state, document_schema, coverage_report)

        trace = self.log_action(
            "gemini_reading_completed",
            {
                "has_pdf": bool(pdf_paths),
                "pdf_count": len(pdf_paths),
                "total_units": len(source_units),
                "pages_covered": sorted(list(pages_covered)),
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
            "document_schema": document_schema,
            "source_units": source_units,
            "reasoning_trace": [trace],
        }
        if reader_decision is not None:
            result["agent_decision"] = reader_decision
        return result
