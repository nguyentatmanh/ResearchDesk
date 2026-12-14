"""Pydantic request schemas shared across Multi-Agent Research RAG API routers."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from core.comparison_plan import resolve_comparison_timeout_seconds
from core.task_scheduler import ParallelPolicy


class CreateRunRequest(BaseModel):
    question: Optional[str] = None
    query: Optional[str] = None
    document_ids: Optional[list[str]] = None
    document_id: Optional[str] = None
    auto_scout: bool = False
    parallel_retrieval: bool | None = None
    parallel_policy: ParallelPolicy = ParallelPolicy.AUTO
    comparison_plan: bool = False
    comparison_timeout_seconds: float = Field(default_factory=resolve_comparison_timeout_seconds, gt=0, allow_inf_nan=False)
    token_budget: int | None = Field(default=None, gt=0, strict=True)
    profile: Optional[str] = "balanced"
    model: Optional[str] = None
    mode: Optional[str] = None
    agent_modes: Optional[dict[str, str]] = None
    max_iterations: Optional[int] = Field(default=2, ge=0)
    chat_history: Optional[list[dict[str, str]]] = None
    session_id: Optional[str] = None
    answer_language: Optional[str] = None
    supervisor_mode: Optional[str] = None
    enable_retrieval_strategy_switch: bool = False


class RenameSessionRequest(BaseModel):
    title: str


class DirectResearchRequest(BaseModel):
    query: str
    pdf_path: Optional[str] = None
    document_ids: list[str] | None = None
    auto_scout: bool = True
    parallel_retrieval: bool | None = None
    parallel_policy: ParallelPolicy = ParallelPolicy.AUTO
    comparison_plan: bool = False
    comparison_timeout_seconds: float = Field(default_factory=resolve_comparison_timeout_seconds, gt=0, allow_inf_nan=False)
    token_budget: int | None = Field(default=None, gt=0, strict=True)
    session_id: str | None = None
    answer_language: Optional[str] = None
    supervisor_mode: Optional[str] = None
    enable_retrieval_strategy_switch: bool = False
