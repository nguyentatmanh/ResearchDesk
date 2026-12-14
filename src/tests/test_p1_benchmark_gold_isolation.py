"""Phase 3 (P1b) gold-invariance tests for benchmark_single_vs_pipeline_vs_hub."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

MAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_DIR not in sys.path:
    sys.path.insert(0, MAIN_DIR)

from core.tools import clear_pdf_cache
from eval.benchmark_single_vs_pipeline_vs_hub import (
    _build_corpus,
    _build_tasks,
    run_multi_agent_hub,
    run_multi_agent_pipeline,
)
from modes.cpu_min.reader import CPUMinReaderAgent
from modes.cpu_min.retrieval import CPUMinRetrievalAgent


def test_mutating_gold_labels_does_not_change_pipeline_or_hub_predictions_or_traces(tmp_path: Path):
    """Acceptance criterion: changing gold_facts, expected_answerable, required_entities, and
    gap_trigger_query after fixing inputs MUST produce byte-identical predictions and traces."""
    clear_pdf_cache()
    corpus = _build_corpus(tmp_path)
    tasks = _build_tasks()
    retriever = CPUMinRetrievalAgent()
    reader = CPUMinReaderAgent()

    # Probe representative tasks across answerable, gap/table, and unanswerable trap categories
    sample_tasks = [tasks[0], tasks[8], tasks[12]]
    for orig in sample_tasks:
        mutated = replace(
            orig,
            gold_facts=("ZZZ_FAKE_GOLD_999999", "NEVER_EXISTS_TOKEN"),
            expected_answerable=not orig.expected_answerable,
            required_entities=("MUTATED_ORACLE_ENTITY",),
            gap_trigger_query="LEAKED_ORACLE_TRIGGER_QUERY",
        )

        p1 = run_multi_agent_pipeline(orig, corpus, retriever, reader)
        p2 = run_multi_agent_pipeline(mutated, corpus, retriever, reader)
        assert p1["final_report"] == p2["final_report"]
        assert p1["answer_status"] == p2["answer_status"]
        assert p1["verified_claim_count"] == p2["verified_claim_count"]
        assert p1["trace_actions"] == p2["trace_actions"]

        h1 = run_multi_agent_hub(orig, corpus, retriever, reader)
        h2 = run_multi_agent_hub(mutated, corpus, retriever, reader)
        assert h1["final_report"] == h2["final_report"]
        assert h1["answer_status"] == h2["answer_status"]
        assert h1["verified_claim_count"] == h2["verified_claim_count"]
        assert h1["trace_actions"] == h2["trace_actions"]
