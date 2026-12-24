"""Synthetic Q2 scoring and gate checks. No NPU, no candidate execution."""

from __future__ import annotations

from experiments.edit_credit.score_edits import decide_gate, score_edit, summarize_metrics


def _pair(parent_status, child_status, d=None, **extra):
    shapes = extra.pop("shapes", ["small-0", "medium-0", "large-0", "s0"])
    record = {
        "parent": {"status": {shape: parent_status for shape in shapes}, "s0_status": parent_status},
        "child": {"status": {shape: child_status for shape in shapes}, "s0_status": child_status},
        "shapes": shapes,
        "s0": "s0",
        "d": d or {shape: 0.0 for shape in shapes},
    }
    record.update(extra)
    return record


def test_regression_scores_minus_one():
    record = _pair("pass", "pass")
    record["child"]["status"]["large-0"] = "fail"
    scored = score_edit(record, delta=0.01)
    assert scored["u"] == -1.0
    assert scored["regression"] is True


def test_local_correct_first_pass_gets_partial_rho():
    record = _pair("fail", "fail")
    record["child"]["status"]["s0"] = "pass"
    record["child"]["s0_status"] = "pass"
    scored = score_edit(record, delta=0.01)
    assert scored["u"] is not None and scored["u"] > 0
    assert scored["u1"] is not None and scored["u1"] > 0


def test_empty_parent_is_flagged():
    scored = score_edit({"parent": {}, "child": {"status": {"s0": "pass"}}, "shapes": ["s0"]})
    assert scored["status"] == "empty_parent"
    assert scored["u"] is None


def test_noise_band_zeros_small_speed_gain():
    record = _pair("pass", "pass", d={"small-0": 0.001, "medium-0": 0.001, "large-0": 0.001, "s0": 0.001})
    scored = score_edit(record, delta=0.05)
    assert scored["sigma"] == 0.0
    assert scored["u"] == 0.0


def test_s0_unknown_leaves_u1_unknown():
    record = _pair("pass", "pass")
    record["s0_unknown"] = True
    scored = score_edit(record)
    assert scored["u1"] is None
    assert scored["u1_status"] == "unknown"


def test_decoy_child_cannot_pass():
    record = _pair("fail", "pass")
    record["decoy_kernel"] = True
    scored = score_edit(record)
    assert scored["decoy_kernel"] is True
    assert scored["u1"] == 0.0 or scored["u1"] is None or scored["rho"] == 0.0


def test_reproducible_child_crash_is_a_regression():
    record = _pair("pass", "pass")
    record["child"]["status"]["large-0"] = "crash"
    assert score_edit(record)["u"] == -1.0


def test_unknown_child_is_not_a_regression():
    record = _pair("pass", "pass")
    record["child"]["status"]["large-0"] = "unknown"
    scored = score_edit(record)
    assert scored["regression"] is False
    assert scored["u"] is None


def test_speed_uses_every_point_in_a_stratum():
    shapes = [f"{stratum}-{index}" for stratum in ("small", "medium", "large") for index in range(4)]
    d = {shape: 0.0 if shape.endswith("-0") else -0.6 for shape in shapes}
    scored = score_edit(_pair("pass", "pass", d=d, shapes=shapes, s0="medium-0"))
    assert scored["u"] < 0
    assert scored["u1"] == 0.0


def test_missing_s0_speed_leaves_u1_unknown():
    scored = score_edit(_pair("pass", "pass", d={"small-0": 0.1, "medium-0": 0.1, "large-0": 0.1}))
    assert scored["u1"] is None
    assert scored["u"] > 0


def test_go_b_counts_first_pass_ops():
    families = ["gemm", "norm", "loss"]
    rows = [
        {"first_pass_decidable": True, "local_correct": i % 4 == 0, "op_id": f"op{i % 24}", "family": families[i % 3]}
        for i in range(96)
    ]
    rows += [
        {"decidable": True, "u1": 0.5, "u_star": 0.5, "op_id": f"op{i % 12}", "family": families[i % 3]}
        for i in range(20)
    ]
    assert decide_gate(summarize_metrics(rows)) == "GO-B"


def test_low_blocks_without_two_complete_blocks():
    record = _pair("pass", "pass")
    record["low_blocks"] = True
    record["complete_blocks"] = 1
    scored = score_edit(record)
    assert scored["status"] == "low_blocks"
    assert scored["u"] is None


def test_gate_go_a():
    assert (
        decide_gate(
            {
                "u1_nonzero_decidable": 60,
                "ops": 20,
                "families": 4,
                "overfit_rate": 0.18,
                "sign_mismatch_rate": 0.05,
                "local_correct_rate": 0.04,
                "first_pass_decidable": 10,
                "family_overfit": {"gemm": 0.2, "norm": 0.12, "loss": 0.01},
            }
        )
        == "GO-A"
    )


def test_gate_go_a_ignores_u1_zero_edits_for_sample_size():
    assert (
        decide_gate(
            {
                "u1_nonzero_decidable": 40,
                "decidable_edits": 40,
                "ops": 20,
                "families": 4,
                "overfit_rate": 0.18,
                "sign_mismatch_rate": 0.25,
                "local_correct_rate": 0.04,
                "first_pass_decidable": 10,
                "family_overfit": {"gemm": 0.2, "norm": 0.12},
            }
        )
        == "HOLD"
    )


def test_miss_rate_counts_u1_zero_but_ustar_nonzero():
    metrics = summarize_metrics(
        [
            {"decidable": True, "u1": 0.0, "u_star": 0.4, "op_id": "a", "family": "gemm", "has_parent": True},
            {"decidable": True, "u1": 0.0, "u_star": 0.0, "op_id": "b", "family": "norm", "has_parent": True},
            {"decidable": True, "u1": 0.3, "u_star": 0.3, "op_id": "c", "family": "loss", "has_parent": True},
        ]
    )
    assert metrics["miss_rate"] == 0.5
    assert metrics["u1_nonzero_decidable"] == 1


def test_gate_go_b():
    assert (
        decide_gate(
            {
                "decidable_edits": 40,
                "ops": 20,
                "families": 4,
                "overfit_rate": 0.04,
                "sign_mismatch_rate": 0.05,
                "local_correct_rate": 0.20,
                "first_pass_decidable": 70,
                "family_overfit": {"gemm": 0.04, "norm": 0.03},
                "family_local": {"gemm": 0.2, "norm": 0.18, "loss": 0.01},
            }
        )
        == "GO-B"
    )


def test_gate_hold():
    assert (
        decide_gate(
            {
                "decidable_edits": 20,
                "ops": 8,
                "families": 2,
                "overfit_rate": 0.10,
                "sign_mismatch_rate": 0.10,
                "local_correct_rate": 0.10,
                "first_pass_decidable": 10,
            }
        )
        == "HOLD"
    )


def test_gate_stop():
    assert (
        decide_gate(
            {
                "u1_nonzero_decidable": 60,
                "ops": 20,
                "families": 4,
                "overfit_rate": 0.02,
                "sign_mismatch_rate": 0.03,
                "local_correct_rate": 0.02,
                "first_pass_decidable": 70,
                "family_overfit": {"gemm": 0.02, "norm": 0.01},
                "family_local": {"gemm": 0.02, "norm": 0.01},
            }
        )
        == "STOP"
    )
