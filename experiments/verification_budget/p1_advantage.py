"""Replay the trainer's GRPO outcome advantage for a frozen v4 batch.

The dump is written by the trainer before the actor update. This module only
recomputes that tensor with the same function and reports the absolute error.
It does not score kernels and it does not decide the P2 gate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
VERL_ROOT = REPO / "verl"
for entry in (str(REPO), str(VERL_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage  # noqa: E402

EPSILON = 1e-6
REPLAY_ATOL = 1e-5


def final_rows(rows: list[dict]) -> list[dict]:
    chosen: dict[str, dict] = {}
    for row in rows:
        current = chosen.get(row["session_key"])
        if current is None or current["traj_index"] < row["traj_index"]:
            chosen[row["session_key"]] = row
    return [chosen[key] for key in sorted(chosen)]


def replay_advantages(rows: list[dict]) -> list[float]:
    """Advantage of each final session, in the order ``final_rows`` returns."""
    selected = final_rows(rows)
    if len(selected) < 2:
        raise ValueError("GRPO replay needs at least two final sessions")
    scores = torch.tensor([row["score"] for row in selected], dtype=torch.float32)
    mask = torch.ones(len(selected), 1, dtype=torch.float32)
    advantages, _returns = compute_grpo_outcome_advantage(
        scores.unsqueeze(-1),
        mask,
        np.array([row["uid"] for row in selected], dtype=object),
        epsilon=EPSILON,
        norm_adv_by_std_in_grpo=True,
    )
    return [float(value) for value in advantages[:, 0].tolist()]


def replay_error(payload: dict) -> dict:
    rows = payload["rows"]
    selected = final_rows(rows)
    expected = replay_advantages(rows)
    missing = [row["tq_key"] for row in selected if row["advantage"] is None]
    comparable = [
        (row, replay)
        for row, replay in zip(selected, expected, strict=True)
        if row["advantage"] is not None
    ]
    if not comparable:
        return {"max_abs_error": None, "compared": 0, "missing_advantage": missing, "ok": False}
    error = max(abs(row["advantage"] - replay) for row, replay in comparable)
    return {
        "max_abs_error": error,
        "compared": len(comparable),
        "missing_advantage": missing,
        "ok": error <= REPLAY_ATOL and not missing,
        "atol": REPLAY_ATOL,
    }


def load_dump(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def self_test() -> None:
    advantages = replay_advantages(
        [
            {"session_key": "u_a", "traj_index": 0, "uid": "prompt", "score": 1.0, "advantage": None, "tq_key": "u_a_0"},
            {"session_key": "u_b", "traj_index": 0, "uid": "prompt", "score": 0.0, "advantage": None, "tq_key": "u_b_0"},
        ]
    )
    # Unbiased std of {1, 0} is sqrt(0.5). Advantages are ±1 / that std.
    scale = (0.5) ** 0.5
    assert abs(advantages[0] - (0.5 / scale)) < 1e-5, advantages
    assert abs(advantages[1] - (-0.5 / scale)) < 1e-5, advantages
    payload = {
        "rows": [
            {"session_key": "u_a", "traj_index": 0, "uid": "prompt", "score": 1.0, "advantage": advantages[0], "tq_key": "u_a_0"},
            {"session_key": "u_b", "traj_index": 1, "uid": "prompt", "score": 0.0, "advantage": advantages[1], "tq_key": "u_b_1"},
            {"session_key": "u_b", "traj_index": 0, "uid": "prompt", "score": 9.0, "advantage": advantages[1], "tq_key": "u_b_0"},
        ]
    }
    report = replay_error(payload)
    assert report["ok"], report
    assert report["compared"] == 2
    print("p1 advantage replay self-test passed")


if __name__ == "__main__":
    self_test()
