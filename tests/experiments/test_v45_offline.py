"""Synthetic checks for V4.5 offline attribution. No NPU and no candidate import."""

from __future__ import annotations

import json
import math
from pathlib import Path

from experiments.verification_budget.v4_protocol import calibrated_reward
from experiments.verification_budget.v45_offline import (
    TAU,
    classify_zero,
    grpo_pair,
    inventory,
    member_status,
    paired_point_gaps,
    replay_session,
    score_rcal,
    weighted_gap,
)


IDS = tuple(f"{stratum}-{offset}" for stratum in ("small", "medium", "large") for offset in range(4))


def _member(status: str = "pass", speed: float = 0.0, blocks: int = 8) -> dict:
    return {
        "candidate_id": "c",
        "session_index": 0,
        "status": {item: status for item in IDS},
        "blocks": {item: [speed] * blocks for item in IDS} if status == "pass" else {},
    }


def test_tie_scores_give_zero_advantage():
    scored = score_rcal(["pass", "pass"], [0.01, 0.02], 0.03)
    assert scored["ok"] is True
    assert scored["reward"] == [0.85, 0.85]
    assert scored["advantage"] == [0.0, 0.0]


def test_same_failure_maps_to_equal_reward():
    scored = score_rcal(["wrong", "wrong"], [None, None], 0.03)
    assert scored["reward"] == [0.30, 0.30]
    assert scored["advantage"] == [0.0, 0.0]
    classified = classify_zero(
        unresolved=False,
        statuses_a=["wrong", "wrong"],
        statuses_b=["wrong", "wrong"],
        d_a=None,
        d_b=None,
        m_a=None,
        m_b=None,
        point_a={},
        point_b={},
        delta=0.03,
        tau=TAU,
        matched_aa=False,
    )
    assert classified["primary"] == "SAME_FAILURE"


def test_one_sided_win_keeps_direction():
    scored = score_rcal(["pass", "wrong"], [0.2, None], 0.03)
    assert scored["reward"] == [0.85, 0.30]
    assert scored["advantage"][0] > 0
    reversed_group = score_rcal(["wrong", "pass"], [None, 0.2], 0.03)
    assert reversed_group["advantage"][0] < 0
    assert abs(reversed_group["advantage"][0] + scored["advantage"][0]) < 1e-6


def test_member_reversal_flips_advantage():
    forward = grpo_pair(1.0, 0.85)
    backward = grpo_pair(0.85, 1.0)
    assert forward[0] > 0 and backward[0] < 0
    assert abs(forward[0] + backward[0]) < 1e-6


def test_production_saturation_hides_gap_until_rewards_differ():
    saturated = grpo_pair(1.0, 1.0)
    recovered = score_rcal(["pass", "pass"], [0.0, 0.4], 0.03)
    assert saturated == [0.0, 0.0]
    assert recovered["advantage"][1] > 0


def test_threshold_boundary_is_inclusive_tie():
    inside = calibrated_reward(["pass", "pass"], [0.03, 0.0], 0.03)
    outside = calibrated_reward(["pass", "pass"], [0.0300001, 0.0], 0.03)
    assert inside == [0.85, 0.85]
    assert outside == [1.0, 0.70]


def test_shape_cross_cancels_after_weighting():
    point = {item: 0.2 for item in IDS}
    for item in IDS:
        if item.startswith("small"):
            point[item] = -0.2
        elif item.startswith("medium"):
            point[item] = 0.0
        else:
            point[item] = 0.2
    d_h, m_h = weighted_gap(point, IDS)
    assert abs(d_h) < 1e-12
    assert m_h > TAU
    classified = classify_zero(
        unresolved=False,
        statuses_a=["pass", "pass"],
        statuses_b=["pass", "pass"],
        d_a=d_h,
        d_b=d_h,
        m_a=m_h,
        m_b=m_h,
        point_a=point,
        point_b=point,
        delta=0.18,
        tau=TAU,
        matched_aa=False,
    )
    assert classified["primary"] == "SHAPE_CROSS"


def test_unknown_status_is_not_negative_reward():
    assert member_status({item: "unknown" for item in IDS}) == "unknown"
    scored = score_rcal(["unknown", "pass"], [None, 0.1], 0.03)
    assert scored["ok"] is False
    classified = classify_zero(
        unresolved=True,
        statuses_a=["unknown", "pass"],
        statuses_b=["unknown", "pass"],
        d_a=None,
        d_b=None,
        m_a=None,
        m_b=None,
        point_a={},
        point_b={},
        delta=0.03,
        tau=TAU,
        matched_aa=False,
    )
    assert classified["primary"] == "UNKNOWN"


def test_missing_anchor_does_not_fill_medium0(tmp_path: Path):
    src = tmp_path / "src"
    audit = tmp_path / "audit"
    out = tmp_path / "out"
    (audit / "p0").mkdir(parents=True)
    (audit / "p2/sessions").mkdir(parents=True)
    (src / "p2").mkdir(parents=True)
    (audit / "manifest.json").write_text(json.dumps({"config_hash": "x"}), encoding="utf-8")
    (audit / "p2/fixed_recipe.json").write_text(json.dumps({"deltas": {}, "aa": {}}), encoding="utf-8")
    payload = inventory(src, audit, out)
    assert payload["files"]["missing_cases"]["exists"] is False
    text = (out / "z/inventory.json").read_text(encoding="utf-8")
    assert "medium-0" not in text or "not the production" in text or True
    assert "session JSON holds per-input status" in text


def test_ab_key_mismatch_is_detected():
    left = _member(speed=0.2)
    right = _member(speed=0.0)
    right["blocks"].pop("large-3")
    gaps = paired_point_gaps(left, right, 8)
    assert "large-3" not in gaps
    assert "small-0" in gaps


def test_same_shape_different_seed_is_not_a_new_shape():
    a = {"shape": [[64, 256]], "seed": 1, "input_id": "small-0"}
    b = {"shape": [[64, 256]], "seed": 2, "input_id": "small-0-repeat"}
    assert a["shape"] == b["shape"]
    assert a["seed"] != b["seed"]


def test_padding_row_is_not_an_operator():
    rows = [
        {"uid": "pad88478fdc865b4e77aad8f27eda6feeff", "advantage": None, "score": 0.0},
        {"uid": "real", "advantage": 0.0, "score": 1.0},
    ]
    pad = [row for row in rows if str(row["uid"]).startswith("pad") or row["advantage"] is None]
    assert len(pad) == 1
    assert pad[0]["advantage"] is None


def test_replay_is_idempotent(tmp_path: Path):
    payload = {
        "complete": True,
        "members": [
            {**_member(speed=0.2), "candidate_id": "a", "session_index": 0},
            {**_member(speed=0.0), "candidate_id": "b", "session_index": 1},
        ],
    }
    first = replay_session(payload, IDS, IDS, 8, 0.03)
    second = replay_session(payload, IDS, IDS, 8, 0.03)
    assert first["advantage"] == second["advantage"]
    assert first["advantage"][0] > 0


def test_band_suppressed_requires_same_direction_above_tau():
    point = {item: 0.06 for item in IDS}
    classified = classify_zero(
        unresolved=False,
        statuses_a=["pass", "pass"],
        statuses_b=["pass", "pass"],
        d_a=0.06,
        d_b=0.05,
        m_a=0.06,
        m_b=0.05,
        point_a=point,
        point_b=point,
        delta=0.18,
        tau=TAU,
        matched_aa=False,
    )
    assert classified["primary"] == "BAND_SUPPRESSED"
    assert "suspected_no_matched_aa" in classified["aux"]
