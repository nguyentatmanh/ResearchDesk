"""General-purpose sandboxed SymPy expression/equation evaluator for LLM-authored math."""

from __future__ import annotations

import ast
import re
from typing import Any

_SYMPY_BLOCK_RE = re.compile(r"\[SYMPY\]([\s\S]*?)\[/SYMPY\]", re.IGNORECASE)
_PYTHON_SYMPY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n([\s\S]*?(?:sympy|Symbol\(|solve\(|diff\()[\s\S]*?)(?:```|$)", re.IGNORECASE)
_FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.With, ast.AsyncWith, ast.Try, ast.Raise, ast.Delete, ast.Global, ast.Nonlocal)


def _build_safe_env(printed: list[str] | None = None) -> dict[str, Any]:
    import sympy as sp

    def _safe_print(*args: Any, **_kwargs: Any) -> None:
        if printed is not None:
            printed.append(" ".join(str(a) for a in args))

    env: dict[str, Any] = {
        "__builtins__": {"abs": abs, "min": min, "max": max, "round": round, "len": len, "sum": sum, "range": range, "float": float, "int": int, "str": str, "list": list, "tuple": tuple, "print": _safe_print},
        "sp": sp,
        "Symbol": sp.Symbol,
        "symbols": sp.symbols,
        "Eq": sp.Eq,
        "solve": sp.solve,
        "nsolve": sp.nsolve,
        "diff": sp.diff,
        "integrate": sp.integrate,
        "simplify": sp.simplify,
        "expand": sp.expand,
        "factor": sp.factor,
        "sqrt": sp.sqrt,
        "Rational": sp.Rational,
        "pi": sp.pi,
        "E": sp.E,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "log": sp.log,
        "exp": sp.exp,
        "N": sp.N,
        "oo": sp.oo,
    }
    return env


def eval_sympy_program(code: str) -> str:
    """Safely execute a short SymPy snippet (assignments + final `result` or last expression)."""
    raw_lines = [
        ln for ln in (code or "").splitlines()
        if not re.match(r"^\s*(?:import\s+sympy|from\s+sympy\s+import)\b", ln)
    ]
    src = "\n".join(raw_lines).strip()
    if not src or len(src) > 1500:
        return ""
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            return ""
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return ""
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return ""

    printed: list[str] = []
    env = _build_safe_env(printed)
    try:
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()
            if tree.body:
                exec(compile(tree, "<sympy>", "exec"), env, env)
            val = eval(compile(ast.Expression(last_expr.value), "<sympy>", "eval"), env, env)
        else:
            exec(compile(tree, "<sympy>", "exec"), env, env)
            val = env.get("result")
        if printed:
            return "; ".join(p for p in printed if p)[:400]
        if val is None:
            return ""
        if isinstance(val, (list, tuple)):
            return ", ".join(str(v) for v in val[:6])
        return str(val)
    except Exception:
        return ""


def resolve_sympy_blocks(text: str) -> tuple[str, list[dict[str, str]]]:
    """Evaluate any `[SYMPY]...[/SYMPY]` or fenced Python-SymPy blocks in LLM output."""
    if not text:
        return text, []
    has_tag = "[sympy]" in text.lower()
    has_py = "```" in text and any(k in text for k in ("sympy", "Symbol(", "solve(", "diff("))
    if not has_tag and not has_py:
        return text, []
    records: list[dict[str, str]] = []

    def _repl(match: re.Match[str]) -> str:
        code = match.group(1).strip()
        out = eval_sympy_program(code)
        records.append({"code": code, "result": out})
        if out:
            return f"*(Kiểm chứng SymPy: `{out}`)*"
        return ""

    cleaned = _SYMPY_BLOCK_RE.sub(_repl, text)
    cleaned = _PYTHON_SYMPY_FENCE_RE.sub(_repl, cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, records
