"""Regression tests for modal_deploy/benchmark_web.py quota guard, recovery, and scoring."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modal_deploy import benchmark_web


def _build_mini_pack(tmp_path: Path) -> Path:
    pack = tmp_path / "pack"
    (pack / "pdfs").mkdir(parents=True)
    pdf_bytes = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
    pdf_path = pack / "pdfs" / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)
    sha = hashlib.sha256(pdf_bytes).hexdigest()

    gold = {
        "schema_version": 1,
        "documents": {"sample.pdf": {"sha256": sha, "pages": 2}},
        "cases": [
            {
                "id": "A1",
                "category": "SPSR",
                "language": "en",
                "documents": ["sample.pdf"],
                "question": "What is the PER(%) in Table 2?",
                "is_unanswerable": False,
                "gold_facts": ["14.6"],
                "gold_sources": [{"document": "sample.pdf", "page": 2}],
            },
            {
                "id": "C1",
                "category": "unanswerable",
                "language": "vi",
                "documents": ["sample.pdf"],
                "question": "Tổng điện năng tiêu thụ là bao nhiêu kWh?",
                "is_unanswerable": True,
                "gold_facts": [],
                "gold_sources": [],
            },
        ],
    }
    inputs = {
        c["id"]: {
            "pdfs": c["documents"],
            "body": {
                "question": c["question"],
                "document_ids": [f"<{d}>" for d in c["documents"]],
                "mode": "hybrid",
                "supervisor_mode": "hub",
                "auto_scout": False,
                "comparison_plan": False,
                "answer_language": c["language"],
                "max_iterations": 1,
                "chat_history": [],
            },
        }
        for c in gold["cases"]
    }
    (pack / "all-60.json").write_text(json.dumps(gold, ensure_ascii=False), encoding="utf-8")
    (pack / "webapp-inputs.json").write_text(json.dumps(inputs, ensure_ascii=False), encoding="utf-8")
    return pack


def test_qwen_fallback_cancels_immediately_without_contaminating_checkpoint(tmp_path):
    pack = _build_mini_pack(tmp_path)
    gold = json.loads((pack / "all-60.json").read_text(encoding="utf-8"))
    inputs = json.loads((pack / "webapp-inputs.json").read_text(encoding="utf-8"))
    case = gold["cases"][0]
    checkpoint = tmp_path / "A1.json"
    cancelled_runs: list[str] = []
    polled_runs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/runs":
            return httpx.Response(200, json={"id": "run_qwen_1", "quota_mode": "qwen_fallback"})
        if request.method == "POST" and request.url.path == "/api/runs/run_qwen_1/cancel":
            cancelled_runs.append("run_qwen_1")
            return httpx.Response(200, json={"status": "cancelled"})
        if request.method == "GET" and request.url.path.startswith("/api/runs/"):
            polled_runs.append(request.url.path)
            return httpx.Response(200, json={"status": "completed"})
        return httpx.Response(404)

    with httpx.Client(base_url="https://demo.modal.run", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(benchmark_web.BenchmarkStop, match="Qwen"):
            benchmark_web.run_case(
                client,
                case,
                inputs["A1"]["body"],
                {"sample.pdf": "doc_1"},
                checkpoint,
                poll_seconds=0.01,
            )

    assert cancelled_runs == ["run_qwen_1"]
    assert polled_runs == [], "Must not wait for Qwen3-32B GPU completion once qwen_fallback is detected"
    assert not checkpoint.exists(), "Aborted qwen_fallback case must not leave a checkpoint that skips Gemini rerun"


def test_score_and_summary_split_gemini_io_tokens_and_score_refusal(tmp_path):
    pack = _build_mini_pack(tmp_path)
    gold = json.loads((pack / "all-60.json").read_text(encoding="utf-8"))
    case_ans, case_ref = gold["cases"]

    res_ans = {
        "status": "completed",
        "answer_status": "OK",
        "verification_status": "SUPPORTED",
        "report": "Table 2 reports a PER of 14.6% [1].",
        "citation_references": [{"ref_id": 1, "document_id": "doc_1", "page": 2}],
        "run_manifest": {
            "observed": {
                "token_usage": {
                    "calls": [
                        {"provider": "gemini", "status": "reported", "input_tokens": 8000, "output_tokens": 400, "total_tokens": 9500},
                        {"provider": "gemini", "status": "reported", "input_tokens": 2000, "output_tokens": 200, "total_tokens": 2500},
                    ]
                },
                "worker_inference": [{"model": "Qwen/Qwen3-Embedding-8B"}],
                "provider_inference": [{"provider": "gemini", "status": "reported", "served_model": "gemini-3.5-flash-lite"}],
                "retrieval_attempts": [
                    {"dense": {"backend": "remote_worker", "status": "ok"}, "rerank": {"status": "ok"}}
                ],
            }
        },
    }
    row_ans = benchmark_web.score(case_ans, res_ans, {"sample.pdf": "doc_1"})
    assert row_ans["fact_hits"] == 1 and row_ans["pages_hit"] == 1
    assert row_ans["verification_status"] == "SUPPORTED"
    assert row_ans["abstained"] is False
    assert row_ans["gemini_input_tokens"] == 10000
    assert row_ans["gemini_output_tokens"] == 2000  # includes 1400 thinking tokens
    assert row_ans["gemini_tokens"] == 12000

    res_ref = {
        "status": "completed",
        "answer_status": "INSUFFICIENT_EVIDENCE",
        "verification_status": "INSUFFICIENT_EVIDENCE",
        "report": "Tài liệu không đề cập đến tổng điện năng tiêu thụ kWh.",
        "citation_references": [],
        "run_manifest": {"observed": {"token_usage": {"calls": []}}},
    }
    row_ref = benchmark_web.score(case_ref, res_ref, {"sample.pdf": "doc_1"})
    assert row_ref["expected_refusal"] is True
    assert row_ref["abstained"] is True

    out_dir = tmp_path / "results"
    out_dir.mkdir()
    for cid, row, sec in (("A1", row_ans, 18.4), ("C1", row_ref, 9.2)):
        row_full = {**row, "case_id": cid, "run_id": f"r_{cid}", "seconds": sec, "quota_mode": "unlimited"}
        benchmark_web.write_json(out_dir / f"{cid}.json", {"summary": row_full})

    benchmark_web.write_summary(out_dir, ["A1", "C1"])
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["gemini_input_tokens_reported"] == 10000
    assert summary["gemini_output_tokens_reported"] == 2000
    assert summary["gemini_tokens_reported"] == 12000
    assert summary["refusal_hits"] == 1
    assert summary["refusal_expected_in_completed_cases"] == 1
    assert summary["answerable_over_refusals"] == 0
    assert summary["latency_completed_seconds"]["min"] == 9.2
    assert summary["latency_completed_seconds"]["max"] == 18.4


def test_p0_primary_answer_excludes_audit_ledger_normalizes_latex_and_tracks_worker_generate(tmp_path):
    report_with_ledger = (
        "# Research Report\n\n"
        "> Status: INSUFFICIENT_EVIDENCE\n\n"
        "Không đủ bằng chứng để kết luận.\n"
        "<!-- DUAL_REPORT_SPLIT -->\n"
        "# Audit & Verification Ledger\n"
        "Withheld draft: 90,000 observations and 450 transport cost.\n"
    )
    primary = benchmark_web.extract_primary_answer(report_with_ledger)
    assert "90,000" not in primary
    assert "450" not in primary

    case_refused = {
        "id": "D1",
        "category": "SPSR",
        "is_unanswerable": False,
        "gold_facts": ["90,000"],
        "gold_sources": [{"document": "sample.pdf", "page": 1}],
    }
    res_refused = {
        "status": "completed",
        "answer_status": "INSUFFICIENT_EVIDENCE",
        "verification_status": "INSUFFICIENT_EVIDENCE",
        "report": report_with_ledger,
        "citation_references": [{"ref_id": 1, "document_id": "doc_1", "page": 1}],
        "run_manifest": {
            "observed": {
                "token_usage": {
                    "calls": [
                        {"provider": "kaggle", "operation": "api/embed", "http_status": 200},
                        {"provider": "kaggle", "operation": "api/rerank", "http_status": 200},
                        {"provider": "kaggle", "operation": "api/factcheck", "http_status": 200},
                        {"provider": "kaggle", "operation": "generate", "http_status": 200},
                        {"provider": "gemini", "operation": "figure_vision", "http_status": 503, "status": "unreported"},
                    ]
                }
            }
        },
    }
    row_ref = benchmark_web.score(case_refused, res_refused, {"sample.pdf": "doc_1"})
    assert row_ref["fact_hits"] == 0, "INSUFFICIENT_EVIDENCE must never receive fact hits from Audit Ledger"
    assert row_ref["abstained"] is True
    assert row_ref["worker_embed_calls"] == 1
    assert row_ref["worker_rerank_calls"] == 1
    assert row_ref["worker_factcheck_calls"] == 1
    assert row_ref["worker_generate_calls"] == 1
    assert row_ref["gemini_http_errors"] == "503"

    # LaTeX kernel dimensions ($(3\times 3)$, $(5\times 5)$, $(7\times 7)$) match 3*3, 5*5, 7*7
    case_latex = {
        "id": "F2",
        "category": "SPSR",
        "is_unanswerable": False,
        "gold_facts": ["3*3", "5*5", "7*7"],
        "gold_sources": [{"document": "sample.pdf", "page": 3}],
    }
    res_latex = {
        "status": "completed",
        "answer_status": "FIGURE_RESPONSE",
        "verification_status": "SUPPORTED",
        "report": "The MTRCNN branches use $(3\\times 3)$, $(5\\times 5)$, and $(7\\times 7)$ kernels [1].",
        "citation_references": [{"ref_id": 1, "document_id": "doc_1", "page": 3}],
        "run_manifest": {"observed": {"token_usage": {"calls": []}}},
    }
    row_lx = benchmark_web.score(case_latex, res_latex, {"sample.pdf": "doc_1"})
    assert row_lx["fact_hits"] == 3
    assert row_lx["pages_hit"] == 1
    assert row_lx["full_fact_and_page"] is True

    # Offline --rescore updates summary.json & summary.csv from saved case JSONs
    out_dir = tmp_path / "rescore_out"
    out_dir.mkdir()
    benchmark_web.write_json(
        out_dir / "F2.json",
        {
            "run_id": "run_f2",
            "document_ids": {"sample.pdf": "doc_1"},
            "quota_mode": "unlimited",
            "summary": {"case_id": "F2", "seconds": 12.5, "fact_hits": 0},
            "response": res_latex,
        },
    )
    rescored = benchmark_web.rescore_directory(out_dir, [case_latex], ["F2"])
    assert len(rescored) == 1
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["fact_hits"] == 3
    assert summary["full_fact_and_page_cases"] == 1

