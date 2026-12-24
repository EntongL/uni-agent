"""Q2 measurement checks. The fake backend covers control flow; the CPU torch
backend runs small PyTorch modules through the code path the NPU will use."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.edit_credit.measure_edits import FakeBackend, estimate_peak_bytes, launch_isolated, measure_edit

HISTORY = [f"{stratum}-{index}" for stratum in ("small", "medium", "large") for index in range(4)] + ["s0"]
Q1B = HISTORY[:-1]


def _record(shapes=HISTORY, s0="s0", **extra):
    return {
        "op_id": "level1/2_ReLU.py",
        "shapes": list(shapes),
        "s0": s0,
        "device": "npu:0",
        "blocks": 2,
        "points": [
            {
                "input_id": shape,
                "seed": index,
                "tensors": [{"name": "x", "shape": [8, 16 + index], "dtype": "float32"}],
                "expected_output": {"shape": [8, 16 + index]},
            }
            for index, shape in enumerate(shapes)
        ],
        **extra,
    }


def test_interleaves_and_swaps_parent_and_child():
    result = measure_edit(_record(), backend=FakeBackend())
    assert result["order_head"] == ["reference", "parent", "child", "reference", "child", "parent"]
    assert result["score"]["u"] > 0
    assert result["score"]["u1"] > 0
    assert set(result["block_d"]) == set(HISTORY)


def test_q1b_speedup_keeps_single_shape_credit():
    """s0 is medium-0 in Q1b; its speed must reach u1."""
    result = measure_edit(_record(Q1B, "medium-0"), backend=FakeBackend())
    assert result["score"]["u1"] > 0


def test_regression_scores_minus_one_without_timing():
    backend = FakeBackend({"status": {"child": {"large-0": "fail"}}})
    result = measure_edit(_record(Q1B, "medium-0"), backend=backend)
    assert result["score"]["u"] == -1.0
    assert set(result["block_d"]) == {"medium-0"}


def test_reference_failure_is_unknown_not_regression():
    backend = FakeBackend({"status": {"reference": {"large-0": "unknown"}}})
    result = measure_edit(_record(), backend=backend)
    assert result["status"]["child"]["large-0"] == "unknown"
    assert result["score"]["regression"] is False
    assert result["score"]["u"] is None


def test_version_record_only_checks_correctness():
    backend = FakeBackend({"status": {"child": {"small-1": "fail"}}})
    result = measure_edit(_record(kind="version"), backend=backend)
    assert backend.calls == []
    assert result["status"]["child"]["small-1"] == "fail"


def test_timeout_leaves_speed_undecided():
    result = measure_edit(_record(), backend=FakeBackend({"sleep_s": 0.002}), timeout_s=0.1)
    assert result["timed_out"] is True
    assert result["score"]["u"] is None


def test_s0_over_memory_only_removes_u1():
    record = _record()
    record["points"][-1]["tensors"][0]["shape"] = [1024, 1024]
    result = measure_edit(record, backend=FakeBackend({"free_hbm_bytes": 1 << 20}))
    assert result["score"]["u1"] is None
    assert result["score"]["u"] is not None


def test_busy_authorized_card_refuses_to_start():
    with pytest.raises(RuntimeError, match="not idle"):
        measure_edit(_record(), backend=FakeBackend({"busy_devices": ["npu:0"]}))


def test_process_death_on_one_shape_becomes_a_child_failure(tmp_path: Path):
    record = _record(kind="version", fake_script={"die_on": [["child", "large-1"]]})
    result = launch_isolated(record, timeout_s=30, work=tmp_path)
    assert result["status"]["child"]["large-1"] == "crash"
    assert result["status"]["child"]["large-3"] == "pass"
    assert result["deaths"] == {"correctness:child:large-1": 2}


def test_process_death_in_reference_is_unknown(tmp_path: Path):
    record = _record(fake_script={"die_on": [["reference", "small-2"]]})
    result = launch_isolated(record, timeout_s=30, work=tmp_path)
    assert result["status"]["child"]["small-2"] == "unknown"
    assert result["score"]["regression"] is False


def test_peak_estimate():
    assert estimate_peak_bytes({"tensors": [{"shape": [10, 10]}], "expected_output": {"shape": [10, 10]}}) == 1600


REFERENCE = "import torch\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return torch.relu(x)\n"
GOOD = REFERENCE.replace("Model(", "ModelNew(")
TAIL_BUG = GOOD.replace(
    "return torch.relu(x)",
    "out = torch.zeros_like(x); n = x.shape[1] // 16 * 16; out[:, :n] = torch.relu(x[:, :n]); return out",
)


def test_torch_backend_catches_a_dropped_tail(tmp_path: Path):
    pytest.importorskip("torch")
    for name, code in {"ref": REFERENCE, "good": GOOD, "tail": TAIL_BUG}.items():
        (tmp_path / f"{name}.py").write_text(code, encoding="utf-8")
    common = {
        "device": "cpu",
        "reference_path": str(tmp_path / "ref.py"),
        "child_code": str(tmp_path / "tail.py"),
    }
    # Width is 16 + index: only small-0 is a multiple of 16.
    version = _record(Q1B, "small-0", kind="version", **common)
    result = launch_isolated(version, backend_name="cpu", timeout_s=60, work=tmp_path / "v")
    assert result["status"]["child"]["small-0"] == "pass"
    assert all(result["status"]["child"][shape] == "fail" for shape in Q1B if shape != "small-0")

    edit = _record(Q1B, "small-0", parent_code=str(tmp_path / "good.py"), **common)
    result = launch_isolated(edit, backend_name="cpu", timeout_s=60, work=tmp_path / "e")
    assert result["score"]["u"] == -1.0
    assert result["score"]["u1"] is not None
