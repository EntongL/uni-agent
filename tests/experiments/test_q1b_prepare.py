"""Q1b offline contract and export checks. No NPU, no candidate execution."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.edit_credit.export_versions import export_order, snapshot_before_verify
from experiments.edit_credit.q1b_prepare import (
    all_public_tokens,
    extract_model,
    leak_hits,
    leak_hits_excluding_public,
    rewrite_operator_src,
)

ROOT = Path(__file__).resolve().parents[2]
Q1B = ROOT / "experiments/edit_credit/q1b"
TASK = ROOT / "uni_agent/tasks/triton_op_generator/task.py"
TRAINER = ROOT / "verl/verl/trainer/ppo/v1/trainer_base.py"
BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")
REPO = ROOT


def _hidden_payloads():
    manifest_path = Q1B / "hidden_manifest.json"
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sealed = Path(manifest["sealed_dir"])
    rows = []
    for path in sorted(sealed.glob("*.json")):
        if path.name == "prepare_summary.json":
            continue
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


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
    payloads = _hidden_payloads()
    if not payloads:
        return
    visible = Q1B / "agent_visible"
    for payload in payloads:
        public = payload["public_example"]["shape"]
        hidden = [row for row in payload["inputs"] if row["input_id"] != "medium-0"]
        agent_dir = visible / payload["op_id"].replace("/", "_")
        text = (agent_dir / "prompt.txt").read_text(encoding="utf-8") + "\n" + (agent_dir / "reference.py").read_text(encoding="utf-8")
        assert leak_hits(text, hidden, public, payload["public_example"]) == []


def test_hidden_shapes_do_not_leak_into_repo_worktree():
    payloads = _hidden_payloads()
    if not payloads:
        return
    scan_roots = [
        Q1B / "agent_visible",
        Q1B / "contracts.jsonl",
        Q1B / "hidden_manifest.json",
        Q1B / "cpu_reference_public.jsonl",
        ROOT / "experiments/edit_credit",
    ]
    from experiments.edit_credit.q1b_prepare import scan_paths_for_leaks

    hidden_by_op = {payload["op_id"]: payload for payload in payloads}
    hits = scan_paths_for_leaks(scan_roots, hidden_by_op)
    assert hits == []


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
    assert "V4_STOP_BEFORE_UPDATE" in launch or "q1b_launch" in launch
    assert "DRY_RUN" in launch


def test_hidden_and_export_dirs_are_outside_repo():
    manifest_path = Q1B / "hidden_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sealed = Path(manifest["sealed_dir"]).resolve()
    assert REPO.resolve() not in sealed.parents
    assert sealed != REPO.resolve()
    launch_state = Q1B / "launch_state.json"
    if launch_state.exists():
        state = json.loads(launch_state.read_text(encoding="utf-8"))
        run_dir = Path(state["run_dir"]).resolve()
        assert REPO.resolve() not in run_dir.parents
        export_dir = Path(state["configs"]["artifact_export_dir"]).resolve()
        log_dir = Path(state["configs"]["log_dir"]).resolve()
        assert REPO.resolve() not in export_dir.parents
        assert REPO.resolve() not in log_dir.parents


def test_q1b_parquet_row_counts_and_prompt_split():
    launch_state = Q1B / "launch_state.json"
    if not launch_state.exists():
        return
    import pyarrow.parquet as pq

    state = json.loads(launch_state.read_text(encoding="utf-8"))
    batch1 = pq.read_table(state["parquets"]["batch1_dynamic"]["path"])
    batch2 = pq.read_table(state["parquets"]["batch2_dynamic"]["path"])
    control = pq.read_table(state["parquets"]["batch2_original"]["path"])
    assert batch1.num_rows == 27
    assert batch2.num_rows == 27
    assert control.num_rows == 15
    dyn_ids = {((row.get("extra_info") or {}).get("instance_id")) for row in batch1.to_pylist()}
    orig_ids = {((row.get("extra_info") or {}).get("instance_id")) for row in control.to_pylist()}
    dyn_prompt = batch1.to_pylist()[0]["prompt"][0]["content"]
    orig_prompt = control.to_pylist()[0]["prompt"][0]["content"]
    assert "Legal domain" in dyn_prompt
    assert "Legal domain" not in orig_prompt
    assert dyn_ids
    assert orig_ids
