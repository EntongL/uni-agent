"""cudaLLM pilot: legal shapes, the CPU run of the real backend, and the verdict."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.edit_credit import cudallm_pilot as pilot_mod
from experiments.edit_credit.cudallm_points import POINTS, SHAPE_POINTS
from experiments.edit_credit.io_util import read_json, read_jsonl, sha256_file, write_json

HEAD = "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n"


def _source(forward, inputs, init="", args="", init_inputs="[]", name="Model"):
    return (
        f"{HEAD}class {name}(nn.Module):\n"
        f"    def __init__(self{args}):\n        super().__init__()\n        {init or 'pass'}\n"
        f"    def forward(self, *xs):\n        {forward}\n\n"
        f"def get_inputs():\n    return {inputs}\n\ndef get_init_inputs():\n    return {init_inputs}\n"
    )


def _contract(tmp_path, source):
    pytest.importorskip("torch")
    path = tmp_path / "reference.py"
    path.write_text(source, encoding="utf-8")
    from experiments.edit_credit.cudallm_points import build_contract

    return build_contract(path)


def _shapes(contract, name):
    point = next(point for point in contract["points"] if point["input_id"] == name)
    return [tensor["shape"] for tensor in point["tensors"]]


def test_linked_axes_move_together(tmp_path):
    contract = _contract(tmp_path, _source("return xs[0] + xs[1]", "[torch.randn(32, 64), torch.randn(32, 64)]"))
    assert contract["ok"] and not contract["breaks_equality"]
    assert [point["input_id"] for point in contract["points"]] == list(POINTS)
    assert _shapes(contract, "plus1") == [[32, 65], [32, 65]]
    assert _shapes(contract, "half") == [[32, 32], [32, 32]]


def test_square_input_stays_square(tmp_path):
    contract = _contract(tmp_path, _source("return xs[0] @ xs[1]", "[torch.randn(16, 16), torch.randn(16, 16)]"))
    assert _shapes(contract, "plus17") == [[33, 33], [33, 33]]


def test_axis_fixed_by_a_parameter_is_left_alone(tmp_path):
    contract = _contract(tmp_path, _source(
        "return self.fc(xs[0])", "[torch.randn(32, 64)]", init="self.fc = nn.Linear(n, 8)", args=", n", init_inputs="[64]"
    ))
    assert _shapes(contract, "minus1") == [[31, 64]]


def test_equality_is_broken_only_when_it_must_be(tmp_path):
    contract = _contract(tmp_path, _source(
        "return self.fc(xs[0])", "[torch.randn(64, 64)]", init="self.fc = nn.Linear(n, 8)", args=", n", init_inputs="[64]"
    ))
    assert contract["breaks_equality"] and _shapes(contract, "plus1") == [[65, 64]]


def test_even_only_axis_and_random_reference_are_rejected(tmp_path):
    contract = _contract(tmp_path, _source("return F.glu(xs[0], dim=-1)", "[torch.randn(32, 64)]"))
    assert _shapes(contract, "plus1") == [[33, 64]]
    contract = _contract(tmp_path, _source("return xs[0] + torch.rand_like(xs[0])", "[torch.randn(32, 64)]"))
    assert contract == {"ok": False, "reason": "s0_not_finite_or_not_deterministic"}


def test_dropout_reference_is_measured_in_eval_mode_only(tmp_path):
    contract = _contract(tmp_path, _source("return F.dropout(xs[0], 0.5, self.training)", "[torch.randn(32, 64)]"))
    assert contract["modes"] == ["eval"]


def test_resampled_values_keep_range_and_order():
    torch = pytest.importorskip("torch")
    from experiments.edit_credit.cudallm_points import resample

    gen = torch.Generator().manual_seed(0)
    floats = resample(torch.rand(4096), (5000,), gen)
    assert 0 <= floats.min() and floats.max() <= 1 and floats.unique().numel() > 4900
    labels = resample(torch.randint(0, 10, (4, 64)), (4, 65), gen)
    assert labels.shape == (4, 65) and labels.max() < 10 and labels.dtype == torch.int64
    assert torch.equal(resample(torch.randperm(64), (65,), gen).sort().values, torch.arange(65))
    assert set(resample(torch.tensor([0.0, 1.0] * 32), (65,), gen).tolist()) == {0.0, 1.0}
    edges = resample(torch.linspace(0, 1, 64), (65,), gen)
    assert bool((edges[1:] >= edges[:-1]).all())


# --- the whole pipeline on CPU -------------------------------------------------

REFERENCE = _source("return torch.relu_(xs[0])", "[torch.randn(32, 64)]")  # inplace on purpose
GOOD = REFERENCE.replace("class Model(", "class ModelNew(")
KERNELS = {
    "good_relu": GOOD,
    # Drops the tail that does not fill a block of 16.
    "tail_relu": GOOD.replace("return torch.relu_(xs[0])", "x = xs[0]; n = x.shape[1] // 16 * 16; o = torch.zeros_like(x); o[:, :n] = x[:, :n].relu(); return o"),
    # Wraps the index at the tail; repeating old inputs would hide it.
    "wrap_relu": GOOD.replace("return torch.relu_(xs[0])", "x = xs[0]; i = torch.arange(x.shape[1]) % (x.shape[1] // 16 * 16); return x[:, i].relu()"),
    # Hard-codes the published length.
    "fixed_relu": GOOD.replace("return torch.relu_(xs[0])", "return xs[0][:, :64].relu()"),
    # Off by 1e-4: only the strict tolerance rejects it.
    "loose_relu": GOOD.replace("return torch.relu_(xs[0])", "return xs[0].relu() + 1e-4"),
    # Kills the process on odd lengths.
    "crash_relu": GOOD.replace("return torch.relu_(xs[0])", "import os; os._exit(9) if xs[0].shape[1] % 2 else None; return xs[0].relu()"),
}


def _fake_run(root: Path, step: int = 30) -> Path:
    for index, (name, code) in enumerate(KERNELS.items()):
        episode = root / "episodes" / f"cudallm_level1_{name}-{index:032x}"
        for path, text in {"output/kernel_code.py": code, "reference.py": REFERENCE + f"# {name}\n"}.items():
            (episode / path).parent.mkdir(parents=True, exist_ok=True)
            (episode / path).write_text(text, encoding="utf-8")
        write_json(episode / "final-eval/result.json", {"compiled": True, "correctness": True, "decoy_kernel": False})
        session = root / f"agents/step_{step}/session-{index}"
        session.mkdir(parents=True)
        (session / "task.log").write_text(f"writing /workspace/var/runs/x/episodes/{episode.name}/reference.py\nls /work/episodes/...\n", encoding="utf-8")
    decoy = root / "episodes" / f"cudallm_level1_decoy_relu-{99:032x}"
    for path in ("output/kernel_code.py", "reference.py"):
        (decoy / path).parent.mkdir(parents=True, exist_ok=True)
        (decoy / path).write_text(REFERENCE, encoding="utf-8")
    write_json(decoy / "final-eval/result.json", {"compiled": True, "correctness": True, "decoy_kernel": True})
    session = root / f"agents/step_{step}/session-99"
    session.mkdir()
    (session / "task.log").write_text(f"/episodes/{decoy.name}/x", encoding="utf-8")
    return root


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    store, bench = tmp_path / "store", tmp_path / "bench"
    store.mkdir()
    bench.mkdir()
    (bench / "relu.py").write_text(REFERENCE, encoding="utf-8")
    controls = []
    for name, expected in (("good_relu", "pass"), ("tail_relu", "fail")):
        (store / "tmp.py").write_text(KERNELS[name], encoding="utf-8")
        digest = sha256_file(store / "tmp.py")
        (store / "tmp.py").replace(store / f"{digest}.py")
        controls.append((name, "relu.py", digest, "[torch.randn(16, 128)]", expected))
    monkeypatch.setattr(pilot_mod, "CONTROLS", tuple(controls))
    monkeypatch.setattr(pilot_mod, "CODE_STORE", store)
    monkeypatch.setattr(pilot_mod, "BENCH", bench)
    monkeypatch.setattr(pilot_mod, "EDIT", tmp_path / "repo/experiments/edit_credit")
    real = pilot_mod.measure
    monkeypatch.setattr(pilot_mod, "measure", lambda *a, **k: real(*a, **k, backend="cpu"))
    # The contract subprocess needs the real repository as its working directory.
    repo = Path(__file__).resolve().parents[2]
    spawn = pilot_mod.subprocess.run
    monkeypatch.setattr(pilot_mod.subprocess, "run", lambda *a, **k: spawn(*a, **{**k, **({"cwd": repo} if "cwd" in k else {})}))
    root = _fake_run(tmp_path / "rl")
    out = tmp_path / "pilot"
    frozen = pilot_mod.prepare(root, {30}, set(), out)
    return out, frozen


def test_end_to_end_finds_exactly_the_shape_bugs(pipeline):
    out, frozen = pipeline
    assert frozen["dropped_sessions"] == {"not_passed": 1}
    assert frozen["accepted"] == {"elementwise": 6} and frozen["arms"] == {"control": 2, "main": 6}
    with pytest.raises(SystemExit, match="already frozen"):
        pilot_mod.prepare(Path("x"), {30}, set(), out)

    summary = pilot_mod.run(out, "cpu")
    rows = {row["op_id"].split("/")[-1]: row for row in summary["rows"]}
    tail = ["plus1", "minus1", "plus17"]
    assert rows["good_relu"]["breaks"] is False
    assert rows["tail_relu"]["failed_points"] == tail
    assert rows["wrap_relu"]["failed_points"] == tail
    assert rows["fixed_relu"]["failed_points"] == ["plus1", "plus17"]
    assert rows["crash_relu"]["failed_points"] == tail
    assert rows["loose_relu"]["breaks"] is False and rows["loose_relu"]["strict_only"] == list(SHAPE_POINTS)
    assert summary["decidable"] == 6 and summary["breaks"] == 4
    assert summary["caught_by_single_point"] == {"half": 0, "plus1": 4, "minus1": 3, "plus17": 4}
    assert summary["decision"] == "INSUFFICIENT"
    # A second call reuses every stored result.
    stamp = {path: path.stat().st_mtime_ns for path in (out / "results").glob("*.json")}
    pilot_mod.run(out, "cpu")
    assert stamp == {path: path.stat().st_mtime_ns for path in (out / "results").glob("*.json")}


def test_wrong_control_stops_the_run(pipeline):
    out, _ = pipeline
    jobs = read_jsonl(out / "jobs.jsonl")
    jobs[0]["expected"] = "fail"
    with pytest.raises(SystemExit, match="changed after it was frozen"):
        (out / "jobs.jsonl").write_text("\n".join(json.dumps(job) for job in jobs) + "\n", encoding="utf-8")
        pilot_mod.run(out, "cpu")
    frozen = read_json(out / "frozen.json")
    write_json(out / "frozen.json", {**frozen, "jobs_sha256": sha256_file(out / "jobs.jsonl")})
    with pytest.raises(SystemExit, match="fix the harness first"):
        pilot_mod.run(out, "cpu")


# --- verdict rules, no torch needed --------------------------------------------

JOB = {"job_id": "main-x", "arm": "main", "op_id": "o", "family": "gemm", "axis": {"breaks_equality": False}}


def _result(**changed):
    child = {point: "pass" for point in POINTS} | changed
    return {"status": {"child": child}, "detail": {"child": {}}, "module_mode": "eval"}


def test_judge_needs_s0_new_values_and_a_repeat():
    judge = pilot_mod.judge
    assert judge(JOB, _result(), None)["breaks"] is False
    assert judge(JOB, _result(plus1="fail"), None)["reason"] == "retest_pending"
    assert judge(JOB, _result(plus1="fail"), _result(plus1="crash"))["breaks"] is True
    assert judge(JOB, _result(plus1="fail"), _result())["reason"] == "not_reproducible"
    assert judge(JOB, _result(), _result(plus1="fail"))["reason"] == "not_reproducible"
    assert judge(JOB, _result(s0="fail", plus1="fail"), None)["reason"] == "s0_not_reproduced"
    assert judge(JOB, _result(s0_reseed="fail"), None)["reason"] == "depends_on_values"
    assert judge(JOB, _result(half="unknown"), None)["reason"] == "point_unknown"
    assert judge(JOB, {"error": "hung"}, None)["reason"] == "worker_failed"


def test_collect_finds_flat_and_nested_episodes(tmp_path):
    root = _fake_run(tmp_path / "rl")
    flat, dropped = pilot_mod.collect(root, {30}, None)
    assert len(flat) == 6 and dropped == {"not_passed": 1}

    nested = tmp_path / "nested"
    nested.mkdir()
    (root / "agents").rename(nested / "agents")
    for index, episode in enumerate(sorted((root / "episodes").iterdir())):
        target = nested / f"episodes/agent-{index}/episodes"
        target.mkdir(parents=True)
        episode.rename(target / episode.name)
    rows, dropped = pilot_mod.collect(nested, {30}, None)
    assert dropped == {"not_passed": 1}
    assert [row["episode_id"] for row in rows] == [row["episode_id"] for row in flat]
    assert all(Path(row["kernel"]).is_file() for row in rows)


def test_row_ids_do_not_hide_eval_overlap(monkeypatch):
    names = {pool: set() for pool in pilot_mod.EVAL_POOLS} | {"final_confirm": {"GELU"}}
    monkeypatch.setattr(pilot_mod, "load_eval_names", lambda: names)
    ops = ["cudallm/level1/GELU_1052", "cudallm-sow/level1/01810_GELU_1052", "cudallm-sow/level1/03029_mish_gelu"]
    kept, removed = pilot_mod.drop_eval_overlap([{"op_id": op} for op in ops])
    assert [row["op_id"] for row in kept] == ops[2:] and removed == sorted(ops[:2])


def test_thresholds_and_weights():
    assert [pilot_mod.decide(rate, 100) for rate in (0.10, 0.07, 0.05, 0.049)] == [
        "OPTION_B", "EXTEND_TO_300", "EXTEND_TO_300", "OPTION_C"
    ]
    assert pilot_mod.decide(0.5, 89) == "INSUFFICIENT"
    assert pilot_mod.weighted_rate({"a": [1, 1], "b": [0]}, {"a": 1.0, "b": 3.0}) == 0.25


def test_short_family_is_topped_up_from_elementwise():
    order = {"elementwise": [{"op_id": f"e{i}"} for i in range(9)], "loss": [{"op_id": "l0"}, {"op_id": "l1"}]}
    accepted, examined = pilot_mod.fill_quota(
        order, {"elementwise": 3, "loss": 3}, lambda row: {"ok": row["op_id"] not in {"e0", "l1"}, "reason": "x"}
    )
    assert [row["op_id"] for row in accepted] == ["e1", "e2", "e3", "l0", "e4", "e5"]
    assert len(examined) == 8


def test_paired_steps_report_discordant_tasks():
    jobs, results = [], {}
    for index in range(8):
        for arm, broken in (("main", index < 6), ("compare", False)):
            job = {**JOB, "job_id": f"{arm}-{index}", "arm": arm, "op_id": f"o{index}"}
            jobs.append(job)
            changed = {"plus1": "fail"} if broken else {}
            results[f"{job['job_id']}.A"] = _result(**changed)
            results[f"{job['job_id']}.B"] = _result(**changed)
    frozen = {"run_dir": "r", "steps": [30], "compare_steps": [10], "weights": {"gemm": 8.0}, "min_decidable": 8}
    summary = pilot_mod.summarize(jobs, results, frozen)
    assert summary["decision"] == "OPTION_B" and summary["raw_rate"] == 0.75
    assert summary["paired"]["only_main_breaks"] == 6 and summary["paired"]["exact_mcnemar_p"] == pytest.approx(0.03125)
