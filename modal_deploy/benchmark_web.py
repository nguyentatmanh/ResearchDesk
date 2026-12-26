"""Run the SciEGQA benchmark through the deployed ResearchDesk WebApp."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

import httpx


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK = ROOT / "output" / "pdf" / "modal-60"
BATCH_GROUPS = {"pilot": "A", "new": "DEFGHIJK", "all": "ABCDEFGHIJK"}
TERMINAL = {"completed", "failed", "cancelled"}
SUMMARY_FIELDS = (
    "case_id", "category", "status", "answer_status", "verification_status", "seconds", "run_id",
    "fact_hits", "facts_expected", "pages_hit", "pages_expected", "pages_cited", "full_fact_and_page",
    "expected_refusal", "abstained", "gemini_reported_calls",
    "gemini_input_tokens", "gemini_output_tokens", "gemini_tokens", "gemini_unreported_calls",
    "gemini_http_errors", "worker_embed_calls", "worker_rerank_calls", "worker_factcheck_calls",
    "worker_generate_calls", "remote_models", "gemini_models", "dense_backend", "dense_status",
    "rerank_status", "quota_mode",
)

_ANSWER_STOP_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"#\s+(?:Audit\s*&\s*Verification\s+Ledger|Sổ\s+cái\s+Thẩm\s+định)"
    r"|##\s+(?:[23]\.\s*)?(?:Evidence\s+References|Danh\s+mục\s+Tài\s+liệu\s+Trích\s+dẫn|Research\s+Limitations)"
    r"|###\s+(?:PDF\s+Evidence\s+References|\[Note\]\s+Unverified|\[Lưu\s+ý\]\s+Các\s+nhận\s+định\s+chưa\s+xác\s+minh"
    r"|Contradicted\s+Draft\s+Assertions|Unverified\s+or\s+Missing\s+Aspects|Supplementary\s+Document\s+Notes)"
    r"|##\s+1\.\s+Contradiction\s+Notice\s*\(No\s+Verified\s+Findings\)"
    r")",
    re.IGNORECASE,
)
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"#\s+(?:Research\s+Report|Báo\s+cáo\s+Nghiên\s+cứu)\s*:"
    r"|##\s+1\.\s+(?:Verified\s+Answer|Verified\s+Findings|Nội\s+dung\s+Trả\s+lời)"
    r"|>\s*\*\*(?:Verification\s+Status|Trạng\s+thái\s+Thẩm\s+định|NLI\s+Verification\s+Confidence"
    r"|Contradiction\s+Notice|Partial\s+Evidence|Insufficient\s+Evidence|Contradicted"
    r"|Chưa\s+đủ\s+bằng\s+chứng|Extracted\s+Figure)\b"
    r"|---+\s*$"
    r")",
    re.IGNORECASE,
)
_REFUSAL_ANSWER_STATUSES = {"INSUFFICIENT_EVIDENCE", "NOT_FOUND_IN_DOCUMENT", "CLARIFICATION_NEEDED"}


def extract_primary_answer(report: str) -> str:
    """Extract only the verified primary answer, excluding Audit Ledger, references, and withheld claims."""
    raw = str(report or "")
    if "<!-- DUAL_REPORT_SPLIT -->" in raw:
        raw = raw.split("<!-- DUAL_REPORT_SPLIT -->", 1)[0]
    kept: list[str] = []
    for line in raw.splitlines():
        if _ANSWER_STOP_HEADING_RE.match(line):
            break
        if _BOILERPLATE_LINE_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


class BenchmarkStop(Exception):
    """Stop scheduling and leave the case files available for the next invocation."""


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def result_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BenchmarkStop(f"Thư mục đang được dùng bởi một lượt benchmark khác. {directory}") from exc
        yield


def endpoint(raw_url: str):
    url = urlsplit(raw_url.strip())
    if (not url.hostname or url.username or url.password or url.query or url.fragment
            or url.path not in ("", "/")):
        raise BenchmarkStop("Nhập URL gốc WebApp, tức địa chỉ bạn dùng để mở ResearchDesk.")
    if url.scheme != "https" and not (
        url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        raise BenchmarkStop("WebApp từ xa cần URL HTTPS.")
    return url.geturl().rstrip("/")


def checked_json(response: httpx.Response):
    if not response.is_success:
        retry = response.headers.get("Retry-After")
        wait = f" Đợi {retry} giây trước khi chạy lại." if retry and retry.isdecimal() else ""
        raise BenchmarkStop(f"{response.request.method} {response.request.url.path} trả HTTP {response.status_code}.{wait}")
    try:
        return response.json()
    except ValueError as exc:
        raise BenchmarkStop(f"{response.request.url.path} chưa trả JSON. Kiểm tra URL WebApp.") from exc


def authenticate(client: httpx.Client, workspace: dict, workspace_path: Path, prompt_admin: bool):
    admin_token = os.getenv("RESEARCHDESK_BENCHMARK_ADMIN_TOKEN", "").strip()
    if prompt_admin and not admin_token:
        admin_token = getpass("APP_ADMIN_TOKEN của WebApp (ẩn khi nhập): ").strip()
        if not admin_token:
            raise BenchmarkStop("Cần nhập APP_ADMIN_TOKEN khi dùng --admin.")
    if admin_token:
        client.headers["X-Admin-Token"] = admin_token
    if workspace.get("visitor_cookie"):
        client.cookies.set("researchdesk_vid", workspace["visitor_cookie"], path="/")
    auth_response = client.get("/api/auth/status")
    status = checked_json(auth_response)
    if admin_token and not status.get("admin_access"):
        raise BenchmarkStop("WebApp không chấp nhận APP_ADMIN_TOKEN đã cung cấp.")
    if status.get("public_demo_mode") and not status.get("admin_access"):
        print(
            "Lưu ý: Đang chạy bằng quyền khách trên WebApp public demo. "
            "Thêm --admin để không bị giới hạn lượt tải PDF và quota Gemini.",
            file=sys.stderr,
            flush=True,
        )
    if not status.get("authenticated"):
        if not status.get("configured"):
            raise BenchmarkStop("WebApp chưa có cấu hình đăng nhập. Kiểm tra cấu hình triển khai.")
        password = getpass("Mật khẩu WebApp (ẩn khi nhập): ")
        login = checked_json(client.post("/api/auth/login", json={"password": password}))
        client.headers["Authorization"] = f"Bearer {login['token']}"
    listing = client.get("/api/documents")
    documents = checked_json(listing)["documents"]
    visitor_cookie = listing.cookies.get("researchdesk_vid") or auth_response.cookies.get("researchdesk_vid")
    if visitor_cookie and workspace.get("visitor_cookie") != visitor_cookie:
        if workspace.get("visitor_cookie"):
            raise BenchmarkStop("WebApp đã đổi phiên khách. Kiểm tra phiên trước khi tiếp tục benchmark.")
        workspace["visitor_cookie"] = visitor_cookie
        write_json(workspace_path, workspace)
    return documents


def get_document(client: httpx.Client, by_hash: dict, path: Path, expected_hash: str):
    if expected_hash in by_hash:
        return by_hash[expected_hash]
    print(f"Đang tải {path.name}...", flush=True)
    with path.open("rb") as stream:
        upload = checked_json(client.post("/api/documents/upload", files={"file": (path.name, stream, "application/pdf")}))
    if upload.get("ingest_status") != "completed" or upload.get("sha256") != expected_hash:
        raise BenchmarkStop(f"WebApp chưa xử lý đầy đủ PDF hoặc SHA-256 khác dữ liệu chuẩn. {path.name}")
    doc_id = upload["document"]["id"]
    by_hash[expected_hash] = doc_id
    return doc_id


def poll(client: httpx.Client, run_id: str, poll_seconds: float):
    deadline = time.monotonic() + 900
    transient_failures = 0
    while True:
        try:
            response = client.get(f"/api/runs/{run_id}", timeout=30)
        except (httpx.TimeoutException, httpx.NetworkError):
            transient_failures += 1
            if transient_failures >= 3:
                raise
        else:
            if response.status_code in {502, 503, 504} and transient_failures < 2:
                transient_failures += 1
            else:
                result = checked_json(response)
                if result["status"] in TERMINAL:
                    return result
                transient_failures = 0
        if time.monotonic() >= deadline:
            raise BenchmarkStop(f"Lượt {run_id} chưa kết thúc sau 15 phút. Chạy lại lệnh để lấy tiếp kết quả.")
        time.sleep(poll_seconds)


def score(case: dict, result: dict, document_ids: dict):
    from eval.strict_metrics import is_strict_abstention, keyword_matches_text, strip_inline_citations

    manifest = result.get("run_manifest") or {}
    observed = manifest.get("observed") or {}
    all_calls = (observed.get("token_usage") or {}).get("calls", [])
    tokens = [event for event in all_calls if event.get("provider") == "gemini"]
    reported = [event for event in tokens if event.get("status") == "reported"]
    gemini_http_errors = [
        str(event.get("http_status"))
        for event in tokens
        if event.get("http_status") not in (None, 200)
    ]
    worker_ok = [
        event for event in all_calls
        if event.get("provider") in {"kaggle", "worker"} and event.get("http_status") == 200
    ]
    worker_ops = Counter(str(event.get("operation") or "") for event in worker_ok)
    has_io_split = bool(reported) and all(
        event.get("input_tokens") is not None and event.get("total_tokens") is not None
        for event in reported
    )
    gemini_in = sum(event["input_tokens"] for event in reported) if has_io_split else None
    gemini_out = sum(event["total_tokens"] - event["input_tokens"] for event in reported) if has_io_split else None
    remote_models = {event["model"] for event in observed.get("worker_inference", []) if event.get("model")}
    gemini_models = {event["served_model"] for event in observed.get("provider_inference", [])
                     if event.get("provider") == "gemini" and event.get("served_model")
                     and event.get("status") in {"reported", "fallback"}}
    attempts = observed.get("retrieval_attempts") or []
    dense = [attempt["dense"] for attempt in attempts if attempt.get("dense")]
    rerank = [attempt["rerank"] for attempt in attempts if attempt.get("rerank")]
    completed = result["status"] == "completed"
    answer_status = result.get("answer_status")
    primary_answer = strip_inline_citations(extract_primary_answer(result.get("report") or "")) if completed else ""
    is_refusal_status = answer_status in _REFUSAL_ANSWER_STATUSES
    abstained = (
        bool(is_refusal_status or is_strict_abstention(primary_answer))
        if completed
        else None
    )
    row = {
        "category": case["category"], "status": result["status"],
        "answer_status": answer_status,
        "verification_status": result.get("verification_status"),
        "expected_refusal": case["is_unanswerable"], "abstained": abstained,
        "gemini_reported_calls": len(reported),
        "gemini_input_tokens": gemini_in,
        "gemini_output_tokens": gemini_out,
        "gemini_tokens": sum(event["total_tokens"] for event in reported) if reported else None,
        "gemini_unreported_calls": len(tokens) - len(reported),
        "gemini_http_errors": ", ".join(gemini_http_errors),
        "worker_embed_calls": worker_ops.get("api/embed", 0),
        "worker_rerank_calls": worker_ops.get("api/rerank", 0),
        "worker_factcheck_calls": worker_ops.get("api/factcheck", 0),
        "worker_generate_calls": worker_ops.get("generate", 0) + worker_ops.get("api/generate", 0),
        "remote_models": ", ".join(sorted(remote_models)),
        "gemini_models": ", ".join(sorted(gemini_models)),
        "dense_backend": ", ".join(sorted({item["backend"] for item in dense if item.get("backend")})),
        "dense_status": ", ".join(sorted({item["status"] for item in dense if item.get("status")})),
        "rerank_status": ", ".join(sorted({item["status"] for item in rerank if item.get("status")})),
    }
    if completed and not case["is_unanswerable"]:
        facts = case["gold_facts"]
        expected = {(document_ids[source["document"]], source["page"]) for source in case["gold_sources"]}
        cited = {(ref.get("document_id"), ref.get("page")) for ref in result.get("citation_references") or []}
        # Only score facts against the verified primary answer when the system actually answered (never Audit Ledger or refusals).
        fact_hits = (
            sum(keyword_matches_text(fact, primary_answer) for fact in facts)
            if answer_status in {"ANSWERED", "FIGURE_RESPONSE", "OK"} and not is_refusal_status
            else 0
        )
        pages_hit = len(expected & cited)
        row.update(
            fact_hits=fact_hits,
            facts_expected=len(facts),
            pages_hit=pages_hit,
            pages_expected=len(expected),
            pages_cited=len(cited),
            full_fact_and_page=bool(facts and fact_hits == len(facts) and expected and pages_hit == len(expected)),
        )
    return row


def run_case(client, case, body, ids, checkpoint: Path, poll_seconds: float):
    resumed = checkpoint.exists()
    state = read_json(checkpoint) if resumed else {
        "session_id": "session_bench_" + uuid4().hex, "document_ids": ids,
    }
    started = time.monotonic()
    if resumed and not state.get("run_id"):
        # A lost POST response may still have created exactly one billed run in this session.
        lookup = client.get(f"/api/sessions/{state['session_id']}")
        runs = [] if lookup.status_code == 404 else checked_json(lookup)["runs"]
        if len(runs) != 1 or runs[0].get("question") != case["question"]:
            raise BenchmarkStop(f"Chưa khôi phục được lượt {case['id']} trong phiên {state['session_id']}. Kiểm tra WebApp và chạy lại lệnh.")
        state["run_id"] = runs[0]["id"]
        write_json(checkpoint, state)
    if not resumed:
        write_json(checkpoint, state)
        response = client.post("/api/runs", json={**body, "session_id": state["session_id"], "document_ids": list(ids.values())})
        if response.status_code in {400, 401, 403, 422, 429}:
            # These HTTP responses reject the request before run admission.
            checkpoint.unlink(missing_ok=True)
        admission = checked_json(response)
        if body.get("mode") != "cpu_min" and admission.get("quota_mode") == "qwen_fallback":
            try:
                client.post(f"/api/runs/{admission['id']}/cancel", timeout=15)
            except httpx.HTTPError:
                pass
            checkpoint.unlink(missing_ok=True)
            raise BenchmarkStop(
                "WebApp đã chuyển sang Qwen vì hạn mức Gemini của khách. "
                "Thêm --admin (hoặc kiểm tra quota Gemini) trước khi chạy tiếp."
            )
        state.update(run_id=admission["id"], quota_mode=admission.get("quota_mode"))
        write_json(checkpoint, state)
    result = poll(client, state["run_id"], poll_seconds)
    seconds = None if resumed else round(time.monotonic() - started, 2)
    row = score(case, result, ids)
    row.update(case_id=case["id"], run_id=state["run_id"], seconds=seconds, quota_mode=state.get("quota_mode"))
    write_json(checkpoint, {**state, "summary": row, "response": result})
    return row


def write_summary(directory: Path, case_ids: list[str]):
    rows = []
    for case_id in case_ids:
        path = directory / f"{case_id}.json"
        if path.is_file() and (row := read_json(path).get("summary")):
            rows.append(row)
    temporary = directory / "summary.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(directory / "summary.csv")
    seconds = sorted(row["seconds"] for row in rows if row["seconds"] is not None and row["status"] == "completed")
    totals = Counter(row["status"] for row in rows)
    gemini_tokens = [row["gemini_tokens"] for row in rows if row.get("gemini_tokens") is not None]
    gemini_in = [row["gemini_input_tokens"] for row in rows if row.get("gemini_input_tokens") is not None]
    gemini_out = [row["gemini_output_tokens"] for row in rows if row.get("gemini_output_tokens") is not None]
    completed_refusals = [row for row in rows if row.get("status") == "completed" and row.get("expected_refusal")]
    completed_answerables = [row for row in rows if row.get("status") == "completed" and not row.get("expected_refusal")]
    full_fact_cases = sum(
        1 for row in completed_answerables
        if (row.get("facts_expected") or 0) > 0 and row.get("fact_hits") == row.get("facts_expected")
    )
    full_fact_and_page_cases = sum(1 for row in completed_answerables if row.get("full_fact_and_page"))
    worker_gen_cases = sum(1 for row in rows if (row.get("worker_generate_calls") or 0) > 0)
    write_json(directory / "summary.json", {
        "terminal_cases": len(rows), "status_counts": dict(totals),
        "latency_completed_seconds": {
            "measured_cases": len(seconds),
            "min": min(seconds) if seconds else None,
            "p50": statistics.median(seconds) if seconds else None,
            "p95": seconds[(95 * len(seconds) + 99) // 100 - 1] if seconds else None,
            "max": max(seconds) if seconds else None,
        },
        "gemini_tokens_reported": sum(gemini_tokens) if gemini_tokens else None,
        "gemini_input_tokens_reported": sum(gemini_in) if gemini_in else None,
        "gemini_output_tokens_reported": sum(gemini_out) if gemini_out else None,
        "gemini_reported_calls": sum(row["gemini_reported_calls"] for row in rows),
        "gemini_unreported_calls": sum(row["gemini_unreported_calls"] for row in rows),
        "worker_http_200_calls": {
            "embed": sum(row.get("worker_embed_calls", 0) for row in rows),
            "rerank": sum(row.get("worker_rerank_calls", 0) for row in rows),
            "factcheck": sum(row.get("worker_factcheck_calls", 0) for row in rows),
            "generate": sum(row.get("worker_generate_calls", 0) for row in rows),
            "generate_cases": worker_gen_cases,
        },
        "fact_hits": sum(row.get("fact_hits", 0) for row in rows),
        "facts_expected_in_completed_cases": sum(row.get("facts_expected", 0) for row in rows),
        "full_fact_cases": full_fact_cases,
        "pages_hit": sum(row.get("pages_hit", 0) for row in rows),
        "pages_expected_in_completed_cases": sum(row.get("pages_expected", 0) for row in rows),
        "pages_cited_total": sum(row.get("pages_cited", 0) for row in rows),
        "full_fact_and_page_cases": full_fact_and_page_cases,
        "refusal_hits": sum(1 for row in completed_refusals if row.get("abstained")),
        "refusal_expected_in_completed_cases": len(completed_refusals),
        "answerable_over_refusals": sum(1 for row in completed_answerables if row.get("abstained")),
        "answerable_hard_refusal_statuses": sum(
            1 for row in completed_answerables if row.get("answer_status") in _REFUSAL_ANSWER_STATUSES
        ),
    })
    return rows


def rescore_directory(directory: Path, cases: list[dict], case_ids: list[str]) -> list[dict]:
    """Re-score saved `<case_id>.json` files offline ($0) using the latest primary-answer rubric."""
    by_id = {case["id"]: case for case in cases}
    rescored = 0
    for cid in case_ids:
        if cid not in by_id:
            continue
        path = directory / f"{cid}.json"
        if not path.is_file():
            continue
        saved = read_json(path)
        result = saved.get("response")
        ids = saved.get("document_ids") or {}
        if not isinstance(result, dict):
            continue
        prev = saved.get("summary") or {}
        row = score(by_id[cid], result, ids)
        row.update(
            case_id=cid,
            run_id=saved.get("run_id") or prev.get("run_id"),
            seconds=prev.get("seconds"),
            quota_mode=saved.get("quota_mode") if "quota_mode" in saved else prev.get("quota_mode"),
        )
        write_json(path, {**saved, "summary": row})
        rescored += 1
    rows = write_summary(directory, case_ids)
    print(f"Đã chấm lại ngoại tuyến {rescored} lượt và cập nhật {directory / 'summary.csv'}", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="URL gốc WebApp hoặc nhập khi được hỏi")
    parser.add_argument("--batch", choices=BATCH_GROUPS, default="pilot", help="pilot = 3, new = 48, all = 60")
    parser.add_argument("--limit", type=int, help="Số câu mới tối đa trong lần gọi lệnh này")
    parser.add_argument("--minutes", type=float, help="Sau thời gian này, dừng gửi câu mới")
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="Thư mục chứa bộ benchmark 60 câu")
    parser.add_argument("--output", type=Path, help="Thư mục lưu và tiếp tục một lượt benchmark")
    parser.add_argument("--admin", action="store_true", help="Nhập APP_ADMIN_TOKEN của WebApp qua ô ẩn")
    parser.add_argument("--mode", choices=("hybrid", "cpu_min"), default="hybrid", help="Dùng cpu_min để kiểm tra ngoại tuyến")
    parser.add_argument("--dry-run", action="store_true", help="Kiểm tra tệp và in kế hoạch tại máy local")
    parser.add_argument("--rescore", action="store_true", help="Chấm lại ngoại tuyến các tệp JSON đã lưu trong --output ($0)")
    args = parser.parse_args(argv)
    if args.rescore and not args.output:
        parser.error("--rescore cần chỉ rõ thư mục kết quả qua --output.")
    if (args.limit is not None and args.limit < 1) or (args.minutes is not None and not 0 < args.minutes < float("inf")):
        parser.error("--limit và --minutes cần là số dương hữu hạn.")
    try:
        return run(args)
    except (BenchmarkStop, OSError, ValueError, httpx.RequestError, EOFError) as exc:
        print(f"Dừng benchmark. {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Đã dừng. Chạy lại cùng lệnh để lấy tiếp kết quả.", file=sys.stderr)
        return 130


def run(args):
    gold_path = args.pack / "all-60.json"
    body_path = args.pack / "webapp-inputs.json"
    gold, payloads = read_json(gold_path), read_json(body_path)
    cases = [case for case in gold["cases"] if case["id"][0] in BATCH_GROUPS[args.batch]]
    case_ids = [case["id"] for case in gold["cases"]]
    if not cases or any(not re.fullmatch(r"[A-K][1-6]", cid) for cid in case_ids):
        raise BenchmarkStop("Tệp all-60.json thiếu câu hỏi hoặc có mã câu không đúng định dạng.")
    selected_pdfs = sorted({pdf for case in cases for pdf in case["documents"]})
    for pdf in selected_pdfs:
        if Path(pdf).name != pdf or hashlib.sha256((args.pack / "pdfs" / pdf).read_bytes()).hexdigest() != gold["documents"][pdf]["sha256"]:
            raise BenchmarkStop(f"PDF khác dữ liệu chuẩn. {pdf}")
    for case in cases:
        body = payloads[case["id"]]["body"]
        if body.get("question") != case["question"] or body.get("document_ids") != [f"<{pdf}>" for pdf in case["documents"]]:
            raise BenchmarkStop(f"Câu hỏi hoặc danh sách tài liệu khác nhãn chuẩn. {case['id']}")
    print(f"Nhóm {args.batch} · {len(cases)} câu · {len(selected_pdfs)} PDF", flush=True)
    if args.dry_run:
        return 0
    if args.rescore:
        with result_lock(args.output):
            rescore_directory(args.output, cases, case_ids)
        return 0

    url = endpoint(args.url or input("URL WebApp ResearchDesk: "))
    slug = re.sub(r"[^a-zA-Z0-9.-]+", "-", urlsplit(url).netloc)
    output = args.output or args.pack / "results" / f"web-{slug}-{args.mode}"
    identity = {"url": url, "mode": args.mode,
                "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (gold_path, body_path)}}
    deadline = time.monotonic() + args.minutes * 60 if args.minutes else float("inf")
    # Disable redirects so a stale deployment URL cannot forward credentials or queries.
    with result_lock(output), httpx.Client(base_url=url, timeout=httpx.Timeout(300, connect=30)) as client:
        workspace_path = output / "workspace.json"
        workspace = read_json(workspace_path) if workspace_path.exists() else {"identity": identity}
        if workspace["identity"] != identity:
            raise BenchmarkStop("URL, chế độ hoặc dataset khác lượt trước. Chọn thư mục --output mới.")
        write_json(workspace_path, workspace)
        print(f"Lưu kết quả tại {output}", flush=True)
        documents = authenticate(client, workspace, workspace_path, args.admin)
        by_hash = {doc["sha256"]: doc["id"] for doc in documents if doc.get("sha256") and doc.get("ingest_status") == "completed"}
        submitted = 0
        try:
            for case in cases:
                cid = case["id"]
                checkpoint = output / f"{cid}.json"
                saved = read_json(checkpoint) if checkpoint.exists() else None
                if saved and saved.get("summary"):
                    continue
                if not saved and (time.monotonic() >= deadline or args.limit == submitted):
                    break
                if saved:
                    ids = saved["document_ids"]
                else:
                    ids = {pdf: get_document(client, by_hash, args.pack / "pdfs" / pdf, gold["documents"][pdf]["sha256"])
                           for pdf in case["documents"]}
                    if time.monotonic() >= deadline:
                        break
                    submitted += 1
                body = {**payloads[cid]["body"], "mode": args.mode}
                print(f"Đang xử lý {cid}...", flush=True)
                row = run_case(client, case, body, ids, checkpoint, poll_seconds=3)
                duration = f"{row['seconds']:.2f} giây" if row["seconds"] is not None else "đã lấy lại"
                print(f"{cid} · {row['status']} · {duration}", flush=True)
                if row["quota_mode"] == "qwen_fallback":
                    raise BenchmarkStop("WebApp đã chuyển sang Qwen vì hạn mức Gemini. Kiểm tra quota trước khi chạy tiếp.")
        finally:
            rows = write_summary(output, case_ids)
    seconds = [row["seconds"] for row in rows if row["seconds"] is not None and row["status"] == "completed"]
    print(f"Đã lưu {len(rows)} lượt cuối tại {output / 'summary.csv'}", flush=True)
    if seconds:
        print(f"Trung vị thời gian mỗi câu hoàn tất đã đo được là {statistics.median(seconds):.1f} giây.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    raise SystemExit(main())
