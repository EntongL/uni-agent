"""Translate a final KernelGYM response into a scalar Task reward."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from uni_agent.tasks.kernel_bench.reward import attach_reward, normalize_metrics

# KernelBench saturates its speedup term at 2x. This task uses the same
# components, but a 1.2x kernel already receives the full speedup weight.
_KERNEL_BENCH_WEIGHTS: dict[str, float] = {"target_speedup": 1.2}


def _optional_number(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"KernelGYM field {field!r} must be numeric when present") from exc
    if not math.isfinite(number):
        raise ValueError(f"KernelGYM field {field!r} must be finite when present")
    return number


def _count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return int(value)


def _case_counts(case_summary: Mapping[str, Any] | None, *, correct: bool) -> tuple[int, int, int]:
    """Prefer KernelGYM case counts; fall back to its binary correctness flag."""
    if isinstance(case_summary, Mapping):
        total = _count(case_summary.get("total_cases"))
        passed = _count(case_summary.get("passed_cases"))
        if total is not None and passed is not None and total > 0:
            passed = min(max(passed, 0), total)
            failed = _count(case_summary.get("failed_cases"))
            if failed is None:
                failed = total - passed
            return total, passed, max(failed, 0)
    if correct:
        return 1, 1, 0
    return 0, 0, 0


def _apply_kernel_bench_reward(
    result: dict[str, Any],
    reward_weights: Mapping[str, float] | None,
) -> dict[str, Any]:
    """Score with KernelBench's components. Decoys and unfinished runs stay at 0.

    A finished non-decoy kernel receives AST 0.05, compile 0.25, correctness
    ``0.40 * pass_rate``, and speedup ``0.30 * min(speedup / target, 1) * pass_rate``.
    The default target is 1.2. ``reward_weights`` replaces any of those values.
    """
    result["reward_mode"] = "kernel_bench"
    if not result["eval_completed"] or result["decoy_kernel"]:
        result["pass_rate"] = 0.0
        result["reward_components"] = {
            "ast": 0.0,
            "compile": 0.0,
            "correctness": 0.0,
            "speedup": 0.0,
            "raw_speedup": 0.0,
            "total": 0.0,
        }
        return result

    total, passed, failed = _case_counts(result["case_summary"], correct=bool(result["resolved"]))
    metrics: dict[str, Any] = {
        "op_name": "kernelgym",
        "ast_check_ok": True,
        "compile_ok": bool(result["compiled"]),
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
    }
    if result["speedup"] is not None:
        metrics["speedup"] = result["speedup"]
    weights = {**_KERNEL_BENCH_WEIGHTS, **dict(reward_weights or {})}
    scored = attach_reward(normalize_metrics(metrics), weights)
    result["reward"] = scored["reward"]
    result["accuracy"] = scored["pass_rate"]
    result["resolved"] = scored["correctness_ok"] is True
    result["pass_rate"] = scored["pass_rate"]
    result["reward_components"] = scored["reward_components"]
    return result


def score_kernelgym_result(
    payload: Mapping[str, Any],
    *,
    reward_mode: str = "staged",
    reward_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return a KernelGYM reward and compact evaluator diagnostics.

    ``staged`` keeps the original scale: a fully correct, non-decoy kernel scores
    1, a completed kernel that compiled but is incorrect scores 0.3, a completed
    kernel that did not compile scores 0.1, and decoys or unfinished evaluations
    stay at 0. Accuracy stays binary and speedup is only reported.

    ``kernel_bench`` uses KernelBench's AST, compile, correctness, and speedup
    components. Speedup reaches its full 0.30 weight at 1.2x unless
    ``reward_weights`` sets another ``target_speedup``.
    """
    if reward_mode not in {"staged", "kernel_bench"}:
        raise ValueError("reward_mode must be 'staged' or 'kernel_bench'")
    status = payload.get("status")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("KernelGYM result must contain a non-empty string 'status'")

    compiled = bool(payload.get("compiled", False))
    correctness = bool(payload.get("correctness", False))
    decoy_kernel = bool(payload.get("decoy_kernel", False))
    completed = status.lower() == "completed"
    correct = completed and compiled and correctness and not decoy_kernel
    if correct:
        reward = 1.0
    elif completed and compiled and not decoy_kernel:
        reward = 0.3
    elif completed and not decoy_kernel:
        reward = 0.1
    else:
        reward = 0.0

    metadata = payload.get("metadata")
    case_summary = metadata.get("case_summary") if isinstance(metadata, Mapping) else None
    if not isinstance(case_summary, Mapping):
        case_summary = None

    error_message = payload.get("error_message")
    if error_message is not None and not isinstance(error_message, str):
        error_message = str(error_message)

    result = {
        "reward": reward,
        "accuracy": float(correct),
        "resolved": correct,
        "eval_completed": completed,
        "status": status,
        "compiled": compiled,
        "correctness": correctness,
        "decoy_kernel": decoy_kernel,
        "reference_runtime_ms": _optional_number(payload.get("reference_runtime"), field="reference_runtime"),
        "kernel_runtime_ms": _optional_number(payload.get("kernel_runtime"), field="kernel_runtime"),
        "speedup": _optional_number(payload.get("speedup"), field="speedup"),
        "case_summary": dict(case_summary) if case_summary is not None else None,
        "error_code": payload.get("error_code"),
        "error_message": error_message,
    }
    if reward_mode == "staged":
        return result
    return _apply_kernel_bench_reward(result, reward_weights)
