"""Offline S-P0 checks: selection, legal domain, split isolation, freeze rules."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.verification_budget.s_prospective import (
    OBSERVATION,
    SEED,
    build_prospective_inputs,
    eligible_pool,
    select_ops,
    split_points,
)


def test_selection_covers_families_and_skips_observation():
    pool, excluded = eligible_pool()
    selected = select_ops(pool, SEED)
    assert len(selected) == 8
    assert len({row["op_id"] for row in selected}) == 8
    assert len({row["family"] for row in selected}) >= 3
    assert not ({row["op_id"] for row in selected} & OBSERVATION)
    assert any(item["reason"] == "sealed_observation" for item in excluded)
    again = select_ops(pool, SEED)
    assert [row["op_id"] for row in again] == [row["op_id"] for row in selected]


def test_prospective_shapes_are_legal_and_not_the_viewed_v4_table():
    built = build_prospective_inputs("level1/9_LogSoftmax.py", 0)
    assert len(built["inputs"]) == 12
    assert built["overlap_with_v4_development_shapes"] == []
    assert built["public_example"]["input_id"] == "medium-0"
    assert built["domain"]["model_visible"]["holdout_points"] is False
    ids = [row["input_id"] for row in built["inputs"]]
    assert len(set(ids)) == 12


def test_split_hides_holdout_ids_from_public_summary():
    built = build_prospective_inputs("level2/1_Square_matrix_multiplication_.py", 1)
    public, holdout = split_points(built["op_id"], built["inputs"], "unit-test-nonce")
    assert public["holdout_ids_sealed"] is True
    assert "holdout_ids" not in public
    assert public["holdout_count"] == 6
    assert len(public["visible_ids"]) == 6
    assert len(holdout) == 6
    visible = set(public["visible_ids"])
    sealed = {row["input_id"] for row in holdout}
    assert visible.isdisjoint(sealed)
    assert "medium-0" not in sealed
    assert public["public_example_in_holdout"] is False
    for stratum in ("small", "medium", "large"):
        assert sum(1 for item in public["visible"] if item["stratum"] == stratum) == 2
        assert sum(1 for item in holdout if item["stratum"] == stratum) == 2
    public_view = {
        "op_id": public["op_id"],
        "holdout_count": public["holdout_count"],
        "holdout_sha256": public["holdout_sha256"],
        "visible_count": len(public["visible_ids"]),
    }
    dumped = json.dumps(public_view)
    for row in holdout:
        assert json.dumps(row["shape"]) not in dumped


def test_linked_axes_stay_tied():
    square = build_prospective_inputs("level2/1_Square_matrix_multiplication_.py", 2)
    for row in square["inputs"]:
        left, right = row["shape"]
        assert left == right and left[0] == left[1]
    matvec = build_prospective_inputs("level2/4_Matrix_vector_multiplication_.py", 3)
    for row in matvec["inputs"]:
        left, right = row["shape"]
        assert left[1] == right[0] and right[1] == 1
    loss = build_prospective_inputs("level1/28_MSELoss.py", 4)
    for row in loss["inputs"]:
        assert row["tensors"][0]["shape"] == row["tensors"][1]["shape"]
