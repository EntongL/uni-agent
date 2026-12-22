"""F is chosen only from the four pilots, and only after an A/A noise band exists."""

from __future__ import annotations

import math

import pytest

from experiments.verification_budget.p2_score import (
    LN_103,
    PILOT_OPS,
    aa_delta,
    budget_from_f2,
    choose_fixed_recipe,
    marginal_actions,
)


def _ids():
    return [f"{stratum}-{offset}" for stratum in ("small", "medium", "large") for offset in range(4)]


def _member(speed: float, status: str = "pass") -> dict:
    return {"status": {item: status for item in _ids()}, "blocks": {item: [speed] * 8 for item in _ids()}}


def _op(op_id: str, family: str, left: float, right: float, distinct: bool = True) -> dict:
    return {
        "op_id": op_id,
        "family": family,
        "group_id": f"g-{op_id}",
        "inputs": _ids(),
        "sessions": {"A": [_member(left), _member(right)], "B": [_member(left), _member(right)]},
        "check_s": {item: 0.0 for item in _ids()},
        "block_s": {item: [0.0] * 8 for item in _ids()},
        "compile_s": 0.0,
        "two_distinct_correct": distinct,
    }


def _pilots(**kwargs):
    families = ("elementwise", "reduce", "norm", "gemm")
    return [_op(op_id, family, 0.4, 0.0, **kwargs) for op_id, family in zip(PILOT_OPS, families, strict=True)]


def test_noise_band_uses_the_published_floor():
    assert aa_delta([0.0] * 40) == LN_103
    assert aa_delta([0.2] * 40) == 0.2
    with pytest.raises(ValueError):
        aa_delta([0.01] * 39)


def test_recipe_choice_rejects_a_screen_operator():
    ops = _pilots()
    ops.append(_op("level1/22_Tanh.py", "elementwise", 0.4, 0.0))
    deltas = {row["family"]: math.log(1.03) for row in ops}
    budgets = budget_from_f2(ops[:4])
    with pytest.raises(ValueError, match="four pilot"):
        choose_fixed_recipe(ops, deltas, budgets)


def test_equal_loss_keeps_the_pre_registered_recipe_order():
    ops = _pilots()
    deltas = {row["family"]: math.log(1.03) for row in ops}
    budgets = budget_from_f2(ops)
    chosen = choose_fixed_recipe(ops, deltas, budgets)
    assert chosen["frozen"] is True
    assert chosen["recipe"] == "F1"
    assert chosen["read_ops"] == list(PILOT_OPS)


def test_hold_when_no_pilot_has_two_different_correct_kernels():
    ops = _pilots(distinct=False)
    deltas = {row["family"]: math.log(1.03) for row in ops}
    budgets = budget_from_f2(ops)
    chosen = choose_fixed_recipe(ops, deltas, budgets)
    assert chosen["frozen"] is False
    assert chosen["reason"] == "no_two_distinct_correct_implementations"


def test_marginal_action_records_a_negative_gain():
    op = _op(PILOT_OPS[0], "elementwise", 0.4, 0.0)
    rows = marginal_actions(op, "F1", math.log(1.03), budget_from_f2([op])["elementwise"])
    repeat = [row for row in rows if row["action"] == "Repeat" and row["direction"] == "A_observed_B_truth"]
    assert repeat and repeat[0]["feasible"] is True
    assert repeat[0]["delta_loss"] == 0
    oracle = [row for row in rows if row["action"] == "Oracle"]
    assert oracle and all(row["deployable"] is False for row in oracle)
