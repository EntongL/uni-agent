"""RR0 reward reconstruction, grouping, and sampling."""

from __future__ import annotations

from experiments.edit_credit.reward_replay import grpo_advantages, reconstruct_reward, stratified_sample


def test_correctness_speedup_formula():
    assert reconstruct_reward(1.0, 0.4, False, True) == 0.6
    assert abs(reconstruct_reward(1.0, 3.0, False, True) - 1.0) < 1e-12
    mid = reconstruct_reward(1.0, 1.5, False, True)
    assert 0.6 < mid < 1.0
    assert reconstruct_reward(0.0, 2.0, False, False) == 0.0
    assert reconstruct_reward(0.0, 2.0, False, False, compiled=True) == 0.05
    assert reconstruct_reward(1.0, 2.0, True, True) == 0.0
    assert reconstruct_reward(0.0, float("nan"), False, True, compiled=True, error_code="VERIFIER_PROTOCOL", eval_completed=False) == 0.0


def test_grpo_zero_when_tied():
    assert grpo_advantages([0.6, 0.6, 0.6, 0.6]) == [0.0, 0.0, 0.0, 0.0]
    values = grpo_advantages([0.0, 1.0])
    assert values[0] < 0 < values[1]


def test_stratified_sample_is_deterministic_and_enriches_ties():
    groups = []
    for index in range(30):
        groups.append({
            "group_id": f"g{index}",
            "same_reward": index < 10,
            "family": "gemm" if index % 2 == 0 else "elementwise",
            "overlap_any300": index % 3 == 0,
        })
    first = stratified_sample(groups, n=24, seed=20261228)
    second = stratified_sample(groups, n=24, seed=20261228)
    assert first["selected_ids"] == second["selected_ids"]
    assert first["n_selected"] == 24
    tie_share = sum(1 for group in first["selected"] if group["same_reward"]) / 24
    assert tie_share >= 10 / 30
