"""Translate one agent's review into the existing inputs of its recipient."""

from copy import deepcopy
import json
import re

from core.state import AgentState


def _terms(text: str) -> set[str]:
    # A disputed measurement must not itself boost passages repeating that number.
    return {word for word in re.findall(r"[^\W\d_]+", text.casefold()) if len(word) >= 3}


def revision_note(state: AgentState) -> str:
    return (state.get("critic_feedback") or {}).get("revision_note", "")


def revision_terms(state: AgentState) -> set[str]:
    return set((state.get("critic_feedback") or {}).get("revision_terms", ()))


def focus_matches(text: str, terms: set[str]) -> int:
    return len(terms.intersection(_terms(text))) if terms else 0


def is_focused_retrieval(state: AgentState) -> bool:
    return bool((state.get("critic_feedback") or {}).get("retrieval_focus"))


def prepare_handoff_input(state: AgentState, request: dict) -> AgentState:
    """Build a recipient-only view. Requests may rank existing sources, never supply new ones."""
    from core.agent_executor import COMMON_TASK_STATE_KEYS, ROLE_SCOPED_STATE_KEYS, _sanitize_document_schema

    role = request.get("recipient")
    keys = COMMON_TASK_STATE_KEYS | ROLE_SCOPED_STATE_KEYS.get(role, frozenset()) | {"critic_feedback"}
    view = {key: deepcopy(value) for key, value in state.items() if key in keys}
    view["pending_tasks"] = deepcopy([task for task in state.get("pending_tasks") or []
                                      if isinstance(task, dict) and task.get("role") == role])
    if "document_schema" in view:
        view["document_schema"] = _sanitize_document_schema(view["document_schema"], role)
    focus = [point for point in (request.get("focus") or []) if isinstance(point, str) and point.strip()]
    recipient = request.get("recipient")
    if recipient == "retrieval":
        queries = [*focus[:3], state.get("query", ""), *(state.get("sub_queries") or [])]
        view["sub_queries"] = list(dict.fromkeys(q for q in queries if q))
        feedback = dict(view.get("critic_feedback") or {})
        if focus:
            feedback["retrieval_focus"] = True
        strategy_hint = request.get("strategy_hint")
        if isinstance(strategy_hint, str) and strategy_hint.strip():
            feedback["strategy_hint"] = strategy_hint.strip()
            view["retrieval_strategy"] = strategy_hint.strip()
            view["top_k"] = min(20, max(int(state.get("top_k") or 8) + 4, 10))
            if strategy_hint.strip() == "broad_lexical_bilingual":
                view["alpha"] = min(float(state.get("alpha") or 0.5), 0.35)
        if feedback:
            view["critic_feedback"] = feedback
        return view
    if recipient not in {"reader", "summarizer"}:
        return view

    source_ids = {key for key in (request.get("source_ids") or []) if isinstance(key, str)}
    terms = _terms(" ".join(focus))

    def priority(item: dict) -> tuple[bool, int]:
        if not isinstance(item, dict):
            return False, 0
        requested = item.get("id") in source_ids or item.get("chunk_id") in source_ids
        text = str(item.get("text") or item.get("content") or "")
        return requested, focus_matches(text, terms)

    if recipient == "reader":
        view["retrieved_docs"] = sorted(view.get("retrieved_docs") or [], key=priority, reverse=True)
    else:
        view["source_units"] = sorted(view.get("source_units") or [], key=priority, reverse=True)
        feedback = dict(view.get("critic_feedback") or {})
        feedback["revision_terms"] = sorted(terms)
        # Keep review excerpts from looking like packed source-unit headers to fallback parsers.
        review_points = json.dumps(focus, ensure_ascii=False).replace("[Unit ID:", r"\u005bUnit ID:")
        feedback["revision_note"] = (
            "Rà soát lại câu trả lời cho câu hỏi ban đầu. Giữ nguyên các nhận định đã đúng; với các nhận định bị từ chối bên dưới:\n"
            "1) Nếu tài liệu nguồn thực sự có thông tin đó, viết lại nhận định sát từ ngữ, số liệu, tên tập dữ liệu (Train/Valid/Test) và gắn đúng `unit_id` chứa trực tiếp con số/thực thể đó (tách làm 2 nhận định nguyên tử nếu ghép từ 2 trang khác nhau).\n"
            "2) Nếu nhận định không được tài liệu nguồn hỗ trợ rõ ràng (hoặc trích xuất công thức/bảng bị lỗi), LOẠI BỎ hoàn toàn khỏi `claims` và `answer` để bản sửa đạt xác minh sạch.\n"
            "Các điểm cần kiểm tra là phản hồi của tác tử, không phải bằng chứng.\n"
            + review_points
        )
        view["critic_feedback"] = feedback
    return view
