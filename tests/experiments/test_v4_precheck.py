"""P0 checks for cohort isolation, episode export, and trainer-shaped groups."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch

from experiments.verification_budget.v4_precheck import (
    SEED,
    assert_occlusion,
    build_cohort,
    charge,
    contracts_from_cohort,
    occluded_action,
    pool_counts,
    published_interface,
    reject_stale_profile,
    replay_grpo,
    revise_pools,
    session_cost_keys,
    validate_group,
    GroupLedgerError,
)
from uni_agent.framework.framework import GatewayAgentFramework
from uni_agent.gateway.session.types import Trajectory
from uni_agent.tasks.triton_op_generator.task import export_episode_snapshot

BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")
POOLS = Path("/mnt/model/lientong/uni-agent-dsl-demo/experiments/w0_ledger/pools.csv")
SEALED_FILES = {
    "level1/7_GELU_.py",
    "level1/25_cumsum.py",
    "level1/27_masked_cumsum.py",
    "level2/6_LayerNorm.py",
    "level2/8_GroupNorm_.py",
}


class _Result:
    def __init__(self, stdout: str, exit_code: int = 0):
        self.stdout = stdout
        self.stderr = ""
        self.exit_code = exit_code


class _Sandbox:
    def __init__(self, files: dict[str, bytes]):
        self.files = files

    async def exec(self, argv):
        assert argv[:3] == ["find", "/episode", "-type"]
        lines = "\n".join(sorted(self.files))
        return _Result(lines + ("\n" if lines else ""))

    async def read_file(self, path: str) -> bytes:
        return self.files[path]


def test_published_interface_does_not_allocate_the_source_tensor():
    source = (BENCH / "level1" / "1_Matrix_scalar_multiplication.py").read_text(encoding="utf-8")
    interface = published_interface(source)
    assert interface["shapes"] == [[16384 * 4, 4096 * 4]]
    assert interface["scalar_literals"]["s"] == 3.14
    gemm = (BENCH / "level3" / "4_Gemm_Add_ReLU.py").read_text(encoding="utf-8")
    gemm_interface = published_interface(gemm)
    assert gemm_interface["shapes"] == [[1024, 8192]]
    assert gemm_interface["init_args"] == [8192, 8192, [8192]]


def test_dev_cohort_excludes_sealed_ops_and_covers_four_families():
    cohort = build_cohort(BENCH)
    contracts = contracts_from_cohort(cohort)
    dev = [row for row in contracts if row["role"] in {"pilot", "screen", "observation"}]
    ids = {row["op_id"] for row in dev}
    assert SEALED_FILES.isdisjoint(ids)
    assert not any("Pooling" in op or "conv_" in op or "Attention" in op for op in ids)
    pilot = [row for row in contracts if row["role"] == "pilot"]
    assert len(pilot) == 4
    assert {row["family"] for row in pilot} == {"elementwise", "reduce", "norm", "gemm"}
    assert len([row for row in contracts if row["role"] == "screen"]) == 24
    assert len({row["semantic_group"] for row in dev}) == len(dev)
    assert all(len(row["inputs"]) == 12 for row in dev)
    scalar = next(row for row in dev if row["op_id"].endswith("1_Matrix_scalar_multiplication.py"))
    bases = {tuple(row["shape"][0]) for row in scalar["inputs"] if row["input_id"].endswith("-0")}
    assert len(bases) >= 2
    assert scalar["anchor"] == "published-correctness-only"
    gemm = next(row for row in dev if row["op_id"].endswith("4_Gemm_Add_ReLU.py"))
    assert gemm["inputs"][4]["shape"] == [[1024, 8192]]
    assert all(row["rescore_old_candidates"] is False for row in dev)
    assert not any("128x128 stand-in" in " ".join(row["generation"]["notes"]) for row in dev)
    assert cohort["seed"] == SEED


def test_pool_revision_keeps_original_assignment_and_records_shortfall():
    original = (POOLS.read_text(encoding="utf-8"))
    rows = revise_pools(POOLS)
    assert POOLS.read_text(encoding="utf-8") == original
    counts = pool_counts(rows, "pool_v4")
    assert counts["dev_diagnostic"] == 4
    assert counts["sealed_holdout_conflict"] == 2
    assert counts["unseen_test"] == 40
    assert counts["holdout_family"] == 10
    assert counts["final_confirm"] < 40
    cat = next(row for row in rows if row["op"] == "Cat")
    assert cat["pool_v4"] == "final_confirm"
    assert "tensors.dtype" in cat["review"]
    pool = next(row for row in rows if row["op"] == "MaxPool3d")
    assert pool["family_v4"] == "pool"
    assert pool["pool_v4"] == "sealed_holdout_conflict"


def test_same_operator_with_different_uids_stays_two_groups():
    first = validate_group(
        [
            {"uid": "a", "op_id": "sum", "uuid": "1", "run_id": "run"},
            {"uid": "a", "op_id": "sum", "uuid": "2", "run_id": "run"},
        ],
        planned_m=2,
        run_id="run",
    )
    second = validate_group(
        [
            {"uid": "b", "op_id": "sum", "uuid": "3", "run_id": "run"},
            {"uid": "b", "op_id": "sum", "uuid": "4", "run_id": "run"},
        ],
        planned_m=2,
        run_id="run",
    )
    assert first["status"] == "complete"
    assert second["uid"] != first["uid"]


def test_incomplete_group_is_kept_and_duplicate_uuid_is_rejected():
    kept = validate_group(
        [{"uid": "a", "op_id": "sum", "uuid": "1", "run_id": "run"}],
        planned_m=2,
        run_id="run",
    )
    assert kept["status"] == "incomplete"
    with pytest.raises(GroupLedgerError, match="duplicate UUID"):
        validate_group(
            [
                {"uid": "a", "op_id": "sum", "uuid": "1", "run_id": "run"},
                {"uid": "a", "op_id": "sum", "uuid": "1", "run_id": "run"},
            ],
            planned_m=2,
            run_id="run",
        )


def test_cross_pid_and_previous_run_profiles_are_rejected():
    with pytest.raises(GroupLedgerError, match="cross-PID"):
        reject_stale_profile(
            {"run_id": "current", "reference_pid": 10, "candidate_pid": 11},
            current_run_id="current",
        )
    with pytest.raises(GroupLedgerError, match="another run"):
        reject_stale_profile(
            {"run_id": "previous", "reference_pid": 10, "candidate_pid": 10},
            current_run_id="current",
        )


def test_unpaid_cells_do_not_change_the_action():
    assert_occlusion(occluded_action, ("pass",), [0.1, -3.0, None, "hidden-pass"])
    assert occluded_action({"paid": ("wrong",), "unpaid": 999}) == "stop"


def test_over_budget_keeps_the_group():
    result = charge(8.0, 3.0, 10.0)
    assert result == {"status": "over_budget", "spent_s": 8.0, "attempted_s": 3.0, "dropped": False}


def test_multi_segment_session_is_charged_once():
    keys = session_cost_keys(
        [
            {"uid": "u", "session_index": 0},
            {"uid": "u", "session_index": 0},
            {"uid": "u", "session_index": 1},
        ]
    )
    assert keys == ["u:0", "u:1"]


def test_equal_rewards_are_zero_advantage_and_one_member_is_not():
    paired = replay_grpo([0.2, 0.2])
    assert torch.max(torch.abs(paired)).item() <= 1e-5
    alone = replay_grpo([0.2, 0.2])
    # A one-row group uses the trainer's mean-0 std-1 fallback.
    single = replay_grpo([0.4])
    assert abs(float(single[0, -1]) - 0.4) < 1e-4
    assert float(torch.max(torch.abs(alone))) <= 1e-5


def test_unfinished_trajectory_mask_zeroes_loss_mask():
    framework = GatewayAgentFramework.__new__(GatewayAgentFramework)
    framework._mask_unfinished_episode = True
    framework._processor = None
    trajectory = Trajectory(
        prompt_ids=[1, 2],
        response_ids=[3, 4],
        response_mask=[1, 1],
        finished=False,
        reward_score=0.7,
    )
    field, _tag = GatewayAgentFramework._trajectory_to_tq_field_and_tag(
        framework,
        trajectory=trajectory,
        sample_fields={},
        session_index=0,
        global_steps=1,
        uid="u",
    )
    assert int(field["response_mask"].sum()) == 0
    assert int(field["loss_mask"].sum()) == 0
    assert float(field["rm_scores"][-1]) == pytest.approx(0.7)
    masked = replay_grpo([0.7, 0.1], mask=[[0, 0], [1]])
    assert float(masked[0].abs().sum()) == 0


def test_export_survives_cleanup_is_idempotent_and_refuses_changed_bytes(tmp_path: Path):
    sandbox = _Sandbox(
        {
            "/episode/reference.py": b"ref",
            "/episode/output/kernel_code.py": b"kernel",
            "/episode/final-eval/result.json": b"{}",
        }
    )
    first = asyncio.run(export_episode_snapshot(sandbox, "/episode", str(tmp_path), instance_id="op/a"))
    assert first["missing_required"] == []
    dest = tmp_path / "op_a"
    assert (dest / "output" / "kernel_code.py").read_bytes() == b"kernel"
    second = asyncio.run(export_episode_snapshot(sandbox, "/episode", str(tmp_path), instance_id="op/a"))
    assert second["files"] == first["files"]
    sandbox.files["/episode/output/kernel_code.py"] = b"changed"
    with pytest.raises(FileExistsError):
        asyncio.run(export_episode_snapshot(sandbox, "/episode", str(tmp_path), instance_id="op/a"))


def test_failed_episode_without_kernel_still_writes_manifest(tmp_path: Path):
    sandbox = _Sandbox({"/episode/reference.py": b"ref"})
    manifest = asyncio.run(export_episode_snapshot(sandbox, "/episode", str(tmp_path), instance_id="missing"))
    assert "output/kernel_code.py" in manifest["missing_required"]
    assert (tmp_path / "missing" / "export_manifest.json").exists()
