"""RR1 contract, reuse, scoring, and gate tests. No NPU, no candidate kernels."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.edit_credit.rr1_contract import (
    H_POINTS,
    build_rr1_contract,
    contract_public_view,
    holdout_seed,
    tensor_shape_key,
)
from experiments.edit_credit.rr1_score import (
    arm_reward,
    decide_gate,
    judge_member,
    needs_retest,
    pairwise_concordance,
    point_label,
    q_of,
    trainer_advantages,
)
from experiments.edit_credit.score_edits import FAIL, PASS, UNKNOWN

HEAD = "import torch\nimport torch.nn as nn\n\n"


def _source(forward, inputs):
    return (
        f"{HEAD}class Model(nn.Module):\n"
        "    def __init__(self):\n        super().__init__()\n"
        f"    def forward(self, x):\n        {forward}\n\n"
        f"def get_inputs():\n    return {inputs}\n\ndef get_init_inputs():\n    return []\n"
    )


def test_holdout_seeds_are_preregistered():
    assert holdout_seed("h1") == 20261229
    assert holdout_seed("h4") == 20261232


def test_holdout_does_not_repeat_main_shapes(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "reference.py"
    path.write_text(_source("return x + 1", "[torch.randn(32, 64)]"), encoding="utf-8")
    contract = build_rr1_contract(path)
    assert contract["ok"] and contract["holdout_ok"]
    keys = [tensor_shape_key(point) for point in contract["points"] if point["input_id"] != "s0_reseed"]
    assert len(keys) == len(set(keys))
    holdout_keys = {tensor_shape_key(point) for point in contract["points"] if point["input_id"] in H_POINTS}
    main_keys = {tensor_shape_key(point) for point in contract["points"] if point["input_id"] not in H_POINTS}
    assert holdout_keys.isdisjoint(main_keys)
    names = [point["input_id"] for point in contract["points"]]
    assert names[:6] == ["s0", "s0_reseed", "half", "plus1", "minus1", "plus17"]
    assert names[6:] == list(H_POINTS)
    public = contract_public_view(contract)
    for point in public["points"]:
        if point["input_id"] in H_POINTS:
            assert "tensors" not in point
            assert "shape_sha256" in point


def test_reuse_requires_full_point_match():
    from experiments.edit_credit.reward_replay_rr1 import reuse_point

    point = {"input_id": "plus17", "seed": 1, "resample": True, "move": [[0, 1]], "size": 81, "tensors": [{"shape": [32, 81]}]}
    member = {"child_hash": "abc"}
    p2 = {"by_child": {}, "results": {}}
    assert reuse_point(p2, member, point, "eval", "ref")["reusable"] is False


def test_point_label_unknown_until_b_confirms_fail():
    a = {"status": {"child": {"plus17": FAIL}, "reference": {"plus17": PASS}}}
    assert point_label("plus17", a, None) == UNKNOWN
    b = {"status": {"child": {"plus17": FAIL}, "reference": {"plus17": PASS}}}
    assert point_label("plus17", a, b) == FAIL
    b_flip = {"status": {"child": {"plus17": PASS}, "reference": {"plus17": PASS}}}
    assert point_label("plus17", a, b_flip) == UNKNOWN


def test_reused_anchors_count_when_only_holdout_is_measured():
    job = {
        "job_id": "j",
        "measure_points": ["h1", "h2", "h3", "h4"],
        "label_points": ["s0", "s0_reseed", "half", "plus1", "minus1", "plus17", "h1", "h2", "h3", "h4"],
    }
    reused = {name: PASS for name in ("s0", "s0_reseed", "half", "plus1", "minus1", "plus17")}
    a = {"status": {"child": {name: PASS for name in ("h1", "h2", "h3", "h4")}, "reference": {}}}
    judged = judge_member(job, a, None, reused)
    assert judged["decidable"] is True
    assert judged["labels"]["s0"] == PASS
    assert judged["labels"]["plus17"] == PASS


def test_unknown_blocks_member_and_q():
    job = {"job_id": "j", "measure_points": ["s0", "s0_reseed", "plus17", "plus1"]}
    a = {"status": {"child": {"s0": PASS, "s0_reseed": PASS, "plus17": PASS, "plus1": UNKNOWN}, "reference": {}}}
    judged = judge_member(job, a, None, {})
    assert judged["decidable"] is False
    assert q_of(judged["labels"], ("plus17", "plus1")) is None


def test_fail_and_decoy_keep_production_reward():
    member = {"logged_reward": 0.05, "measure": False}
    assert arm_reward(member, None, "R1-K2") == 0.05
    assert arm_reward(member, None, "R_H") == 0.05
    decoy = {"logged_reward": 0.0, "measure": False}
    assert arm_reward(decoy, {"plus17": FAIL}, "R2-K2") == 0.0


def test_r1_r2_diverge_on_partial_pass():
    member = {"logged_reward": 1.0, "measure": True}
    labels = {"plus17": FAIL, "plus1": PASS, "s0": PASS, "s0_reseed": PASS}
    assert arm_reward(member, labels, "R1-K2") == 0.0
    assert arm_reward(member, labels, "R2-K2") == 0.5


def test_concordance_ties_and_reference_ties():
    pred = [1.0, 0.5, 0.0]
    ref = [0.9, 0.9, 0.1]
    out = pairwise_concordance(pred, ref)
    assert out["n_pairs"] == 2
    assert out["concordance"] == 1.0
    tied = pairwise_concordance([0.2, 0.2], [0.1, 0.1])
    assert tied["no_reference_order"] is True


def test_trainer_advantages_zero_on_exact_float64_tie():
    values = trainer_advantages([0.6] * 8, dtype="float64")
    assert values == [0.0] * 8
    spread = trainer_advantages([0.0, 1.0], dtype="float64")
    assert spread[0] < 0 < spread[1]


def test_needs_retest_on_fail_or_hash_sample():
    assert needs_retest("job", {"plus17": FAIL}) is True
    # Deterministic 10% sample uses job id hash; just ensure it returns a bool.
    assert needs_retest("job-pass", {"plus17": PASS, "plus1": PASS}) in (True, False)


def test_gate_holds_without_preconditions():
    summary = {
        "preconditions_ok": False,
        "delta_r1": {"mean": 0.2, "ci95": [0.1, 0.3]},
        "delta_r2": {"mean": 0.2, "ci95": [0.1, 0.3]},
        "delta_quant": {"mean": 0.1, "ci95": [0.05, 0.2]},
        "n_complete_groups": 24,
        "n_reference_order_groups": 20,
    }
    assert decide_gate(summary) == "HOLD-REPLAY"


def test_historical_rr0_files_exist_and_are_readable():
    root = Path(__file__).resolve().parents[2] / "experiments" / "edit_credit" / "pilot"
    plan = json.loads((root / "reward_replay_plan.json").read_text(encoding="utf-8"))
    assert plan["rr1"] == "NOT_AUTHORIZED"
    assert plan["sample"]["n_selected"] == 24
