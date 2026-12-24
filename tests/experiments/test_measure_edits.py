"""Fake-backend Q2 measurement checks. No NPU, no candidate execution."""

from __future__ import annotations

from experiments.edit_credit.measure_edits import FakeBackend, estimate_peak_bytes, launch_isolated, measure_edit


def _record(**script):
    shapes = ["small-0", "medium-0", "large-0", "s0"]
    return {
        "shapes": shapes,
        "s0": "s0",
        "device": "npu:0",
        "blocks": 2,
        "points": [
            {"input_id": shape, "tensors": [{"shape": [8, 16]}], "expected_output": {"shape": [8, 16]}}
            for shape in shapes
        ],
        "fake_script": script,
    }


def test_fake_backend_interleaves_reference_parent_child():
    backend = FakeBackend(
        {
            "time_ns": {
                "reference": {shape: 1000 for shape in ["small-0", "medium-0", "large-0", "s0"]},
                "parent": {shape: 1200 for shape in ["small-0", "medium-0", "large-0", "s0"]},
                "child": {shape: 800 for shape in ["small-0", "medium-0", "large-0", "s0"]},
            }
        }
    )
    result = measure_edit(_record(), backend=backend, delta=0.0)
    assert result["npu_used"] is False
    assert result["candidate_code_executed"] is False
    assert result["interleave"] == ["reference", "parent", "child"]
    order = result["interleave_log_head"][0]["order"][:6]
    assert order == ["reference", "parent", "child", "reference", "parent", "child"]
    assert result["score"]["u"] is not None and result["score"]["u"] > 0


def test_fake_backend_regression_scores_minus_one():
    backend = FakeBackend({"status": {"child": {"large-0": "fail"}}})
    result = measure_edit(_record(), backend=backend)
    assert result["score"]["u"] == -1.0
    assert result["score"]["regression"] is True


def test_timeout_without_two_blocks_marks_low_blocks():
    backend = FakeBackend({"sleep_s": 0.01})
    result = measure_edit(_record(), backend=backend, timeout_s=0.0)
    assert result["timed_out"] is True
    assert result["score"]["status"] == "low_blocks"


def test_s0_unknown_when_peak_exceeds_hbm():
    backend = FakeBackend({"free_hbm_bytes": 16})
    record = _record()
    record["points"][-1]["tensors"] = [{"shape": [1024, 1024]}]
    record["points"][-1]["expected_output"] = {"shape": [1024, 1024]}
    result = measure_edit(record, backend=backend)
    assert result["record"]["s0_unknown"] is True
    assert result["score"]["u1"] is None


def test_busy_authorized_card_refuses_to_start():
    backend = FakeBackend({"busy_devices": ["npu:0"]})
    try:
        measure_edit(_record(), backend=backend)
    except RuntimeError as exc:
        assert "not idle" in str(exc)
    else:
        raise AssertionError("expected idle check to fail")


def test_isolated_worker_runs_fake_backend():
    payload = launch_isolated(_record(), backend_name="fake", timeout_s=30)
    assert payload["backend"] == "fake"
    assert payload["npu_used"] is False


def test_peak_estimate_counts_input_output_and_intermediate():
    peak = estimate_peak_bytes({"tensors": [{"shape": [10, 10]}], "expected_output": {"shape": [10, 10]}})
    assert peak == (100 + 100 + 100) * 4
