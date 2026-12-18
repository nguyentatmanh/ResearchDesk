"""
MLOps Data Flywheel Exporter: turns production user feedback (Dislike) & Contradicted/Rejected
runs into a clean, deduplicated JSONL curation dataset for blind-holdout expansion and next-round
NLI / Reranker fine-tuning.

Usage:
    python src/eval/export_feedback_dataset.py --output src/data/feedback_curation.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def export_feedback_dataset(
    *,
    output_path: str | Path,
    queue_path: str | Path | None = None,
    include_likes: bool = False,
) -> dict[str, Any]:
    """
    Collect and deduplicate high-value failure/feedback examples from:
      1. SQLite `user_feedback` joined with `research_runs`
      2. SQLite `research_runs` with `CONTRADICTED` or non-empty `rejected_claims`
      3. Optional `feedback_queue.jsonl` append log
    """
    from core import db
    from core.config import settings

    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    # 1. Load SQLite user_feedback joined with research_runs
    fb_rows = db.list_user_feedback(limit=5000)
    for fb in fb_rows:
        rating = str(fb.get("rating") or "").lower()
        if rating == "like" and not include_likes:
            continue
        run_id = str(fb.get("run_id") or "").strip()
        run = db.get_run(run_id) if run_id else None
        question = str(fb.get("question") or (run.get("question") if run else "") or "").strip()
        key = (run_id or question[:80], question[:200])
        records_by_key[key] = {
            "source": "sqlite_feedback",
            "run_id": run_id,
            "rating": rating,
            "comment": str(fb.get("comment") or ""),
            "question": question,
            "verification_status": str(fb.get("verification_status") or ""),
            "final_report_excerpt": str((run or {}).get("final_report") or "")[:1200],
            "verified_claims": list((run or {}).get("verified_claims") or [])[:20],
            "rejected_claims": list((run or {}).get("rejected_claims") or [])[:20],
            "created_at": str(fb.get("created_at") or ""),
            "curation_label": "needs_review",
        }

    # 2. Scan SQLite research_runs for contradicted / rejected claims even without explicit dislike
    with db.db_session() as conn:
        rows = conn.execute(
            """
            SELECT id, question, status, final_report, verified_claims, rejected_claims, created_at
            FROM research_runs
            ORDER BY created_at DESC
            LIMIT 2000
            """
        ).fetchall()
    for row in rows:
        try:
            r_claims = json.loads(row["rejected_claims"] or "[]")
        except Exception:
            r_claims = []
        if not r_claims:
            continue
        run_id = str(row["id"] or "").strip()
        question = str(row["question"] or "").strip()
        key = (run_id, question[:200])
        if key in records_by_key:
            continue
        try:
            v_claims = json.loads(row["verified_claims"] or "[]")
        except Exception:
            v_claims = []
        records_by_key[key] = {
            "source": "sqlite_rejected_claims",
            "run_id": run_id,
            "rating": "auto_flagged",
            "comment": "",
            "question": question,
            "verification_status": "CONTRADICTED" if not v_claims else "PARTIAL_EVIDENCE",
            "final_report_excerpt": str(row["final_report"] or "")[:1200],
            "verified_claims": list(v_claims)[:20],
            "rejected_claims": list(r_claims)[:20],
            "created_at": str(row["created_at"] or ""),
            "curation_label": "needs_review",
        }

    # 3. Merge feedback_queue.jsonl entries if present
    q_file = Path(queue_path) if queue_path is not None else (Path(settings.DATA_DIR) / "feedback_queue.jsonl")
    if q_file.is_file():
        for raw_line in q_file.read_text(encoding="utf-8").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                entry = json.loads(raw_line)
            except Exception:
                continue
            if not isinstance(entry, dict):
                continue
            rating = str(entry.get("rating") or "").lower()
            if rating == "like" and not include_likes:
                continue
            run_id = str(entry.get("run_id") or "").strip()
            question = str(entry.get("question") or "").strip()
            key = (run_id or question[:80], question[:200])
            if key not in records_by_key:
                records_by_key[key] = {
                    "source": "feedback_queue_jsonl",
                    "run_id": run_id,
                    "rating": rating,
                    "comment": str(entry.get("comment") or ""),
                    "question": question,
                    "verification_status": str(entry.get("verification_status") or ""),
                    "final_report_excerpt": "",
                    "verified_claims": [],
                    "rejected_claims": list(entry.get("rejected_claims") or [])[:20],
                    "created_at": str(entry.get("created_at") or ""),
                    "curation_label": "needs_review",
                }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    exported = list(records_by_key.values())
    with out_file.open("w", encoding="utf-8") as fh:
        for item in exported:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "output_path": str(out_file),
        "exported_count": len(exported),
        "dislikes": sum(1 for r in exported if r.get("rating") == "dislike"),
        "auto_flagged": sum(1 for r in exported if r.get("rating") == "auto_flagged"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Dislike & Contradicted runs for MLOps Data Flywheel.")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "src" / "data" / "feedback_curation.jsonl"),
        help="Destination JSONL path for exported curation dataset.",
    )
    parser.add_argument(
        "--queue-path",
        default=None,
        help="Optional explicit path to feedback_queue.jsonl.",
    )
    parser.add_argument(
        "--include-likes",
        action="store_true",
        help="Also include positive 'like' feedback examples (useful for positive pair mining).",
    )
    args = parser.parse_args(argv)
    summary = export_feedback_dataset(
        output_path=args.output,
        queue_path=args.queue_path,
        include_likes=args.include_likes,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
