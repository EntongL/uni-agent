"""Q1b offline contract and export checks. No NPU, no candidate execution."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.edit_credit.export_versions import export_order, snapshot_before_verify
from experiments.edit_credit.q1b_prepare import extract_model, leak_hits, rewrite_operator_src

ROOT = Path(__file__).resolve().parents[2]
Q1B = ROOT / "experiments/edit_credit/q1b"
TASK = ROOT / "uni_agent/tasks/triton_op_generator/task.py"
TRAINER = ROOT / "verl/verl/trainer/ppo/v1/trainer_base.py"
BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")


def test_model_class_unchanged_after_get_inputs_rewrite():
    source = (BENCH / "level1/2_ReLU.py").read_text(encoding="utf-8")
    example = {
        "seed": 1,
        "tensors": [{"name": "x", "shape": [8, 16], "dtype": "float32"}],
        "init_args": [],
    }
    rewritten = rewrite_operator_src(source, example)
    assert extract_model(source) == extract_model(rewritten)
    assert "torch.rand(8, 16" in rewritten
    assert "4096, 393216" not in rewritten


def test_hidden_shapes_do_not_leak_into_prompt_or_reference():
    contracts = Q1B / "contracts.jsonl"
    if not contracts.exists():
        return
    visible = Q1B / "agent_visible"
    sealed = Q1B / "sealed"
    for path in sorted(sealed.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        public = payload["public_example"]["shape"]
        hidden = [row for row in payload["inputs"] if row["input_id"] != "medium-0"]
        agent_dir = visible / path.name.replace(".json", "")
        text = (agent_dir / "prompt.txt").read_text(encoding="utf-8") + "\n" + (agent_dir / "reference.py").read_text(encoding="utf-8")
        assert leak_hits(text, hidden, public, payload["public_example"]) == []


def test_export_files_follow_verify_order(tmp_path: Path):
    kernel = tmp_path / "kernel_code.py"
    export_dir = tmp_path / "export"
    kernel.write_text("v0\n", encoding="utf-8")
    snapshot_before_verify(kernel_path=kernel, export_dir=export_dir, verify_index=0)
    kernel.write_text("v1\n", encoding="utf-8")
    snapshot_before_verify(kernel_path=kernel, export_dir=export_dir, verify_index=1)
    assert export_order(export_dir) == [0, 1]
    assert (export_dir / "verify-000.kernel_code.py").read_text(encoding="utf-8") == "v0\n"
    assert (export_dir / "verify-001.kernel_code.py").read_text(encoding="utf-8") == "v1\n"


def test_stop_before_update_switch_present_on_worktree():
    trainer = TRAINER.read_text(encoding="utf-8")
    task = TASK.read_text(encoding="utf-8")
    assert "V4_STOP_BEFORE_UPDATE" in trainer
    assert "artifact_export_dir" in task
    launch = (ROOT / "experiments/edit_credit/launch_q1b.sh").read_text(encoding="utf-8")
    assert "V4_STOP_BEFORE_UPDATE" in launch
    assert "DRY_RUN" in launch
