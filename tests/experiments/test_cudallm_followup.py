"""Safe extension, independent all-eligible sampling, and follow-up accounting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.edit_credit import cudallm_followup as follow
from experiments.edit_credit import cudallm_pilot as pilot_mod
from experiments.edit_credit.io_util import read_json, read_jsonl, sha256_file, write_json
from tests.experiments.test_cudallm_pilot import KERNELS, REFERENCE, _fake_run, _result, _source


def _write_task(root: Path, name: str, code: str, step: int, index: int) -> None:
    episode = root / "episodes" / f"cudallm_level1_{name}-{index:032x}"
    for path, text in {"output/kernel_code.py": code, "reference.py": REFERENCE + f"# {name}\n"}.items():
        (episode / path).parent.mkdir(parents=True, exist_ok=True)
        (episode / path).write_text(text, encoding="utf-8")
    write_json(episode / "final-eval/result.json", {"compiled": True, "correctness": True, "decoy_kernel": False})
    session = root / f"agents/step_{step}/session-{index}"
    session.mkdir(parents=True, exist_ok=True)
    (session / "task.log").write_text(
        f"Triton operator task cudallm/level1/{name} produced\n/episodes/{episode.name}/x\n",
        encoding="utf-8",
    )


@pytest.fixture
def extend_env(tmp_path, monkeypatch):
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
    monkeypatch.setattr(follow, "EDIT", tmp_path / "repo/experiments/edit_credit")
    (tmp_path / "repo/experiments/edit_credit/pilot").mkdir(parents=True)
    real = pilot_mod.measure
    def cpu_measure(*a, **k):
        k["backend"] = "cpu"
        return real(*a, **k)

    monkeypatch.setattr(pilot_mod, "measure", cpu_measure)
    repo = Path(__file__).resolve().parents[2]
    spawn = pilot_mod.subprocess.run
    monkeypatch.setattr(pilot_mod.subprocess, "run", lambda *a, **k: spawn(*a, **{**k, **({"cwd": repo} if "cwd" in k else {})}))
    monkeypatch.setattr(follow, "load_split_sets", lambda: ({"level1/keep_train"}, {"level1/keep_val"}))
    monkeypatch.setattr(pilot_mod, "QUOTA", {"elementwise": 2, "softmax": 0, "norm": 0, "reduce": 0, "gemm": 0, "loss": 0})
    monkeypatch.setattr(follow, "QUOTA_300", {"elementwise": 5, "softmax": 0, "norm": 0, "reduce": 0, "gemm": 0, "loss": 0})
    monkeypatch.setattr(follow, "GATE", {"go": 0.10, "hold": 0.05, "min_decidable": 1, "target": 5})

    root = tmp_path / "rl"
    names = ["keep_a", "keep_b", "keep_c", "keep_d", "keep_e", "keep_train", "keep_val"]
    for index, name in enumerate(names):
        _write_task(root, name, KERNELS["good_relu"], 10, index)
    old = tmp_path / "old"
    frozen = pilot_mod.prepare(root, {10}, set(), old)
    summary = pilot_mod.run(old, "cpu")
    write_json(follow.EDIT / "pilot" / "summary.json", summary)
    return {"root": root, "old": old, "frozen": frozen, "summary": summary, "tmp": tmp_path}


def test_unknown_aliases_are_not_merged():
    assert follow.stable_task_id("cudallm/level2/unknown_5285") == "cudallm/level2/unknown_5285"
    assert follow.stable_task_id("cudallm/level1/GELU_1052") == "cudallm/level1/GELU"
    assert follow.stable_task_id("cudallm-sow/level1/01810_GELU_1052") == "cudallm-sow/level1/GELU"
    rows = [
        {"op_id": "cudallm/level2/unknown_1", "reference_hash": "a"},
        {"op_id": "cudallm/level2/unknown_2", "reference_hash": "b"},
        {"op_id": "cudallm/level1/GELU_1052", "reference_hash": "c"},
        {"op_id": "cudallm/level1/GELU_1052", "reference_hash": "c"},
        {"op_id": "cudallm/level1/01810_GELU_1052", "reference_hash": "c"},
    ]
    kept, dropped = follow.dedup_rows(rows)
    assert [row["op_id"] for row in kept] == [
        "cudallm/level2/unknown_1",
        "cudallm/level2/unknown_2",
        "cudallm/level1/01810_GELU_1052",
    ]
    assert [row["op_id"] for row in dropped] == ["cudallm/level1/GELU_1052", "cudallm/level1/GELU_1052"]
    same_op = [
        {"op_id": "cudallm/level1/abs_digamma", "reference_hash": "h1"},
        {"op_id": "cudallm/level1/abs_digamma", "reference_hash": "h1"},
    ]
    kept, dropped = follow.dedup_rows(same_op)
    assert len(kept) == 2 and dropped == []
    different_ref = [
        {"op_id": "cudallm/level1/ReLU_1028", "reference_hash": "r1"},
        {"op_id": "cudallm/level1/ReLU_2976", "reference_hash": "r2"},
    ]
    kept, dropped = follow.dedup_rows(different_ref)
    assert len(kept) == 2 and dropped == []


def test_extension_excludes_original_and_does_not_resample(extend_env):
    old, tmp = extend_env["old"], extend_env["tmp"]
    old_jobs_hash = sha256_file(old / "jobs.jsonl")
    old_summary_hash = sha256_file(old / "summary.json")
    new = tmp / "extend"
    manifest = follow.prepare_extension(old, new, target_total=5, run_dir=extend_env["root"])
    jobs = read_jsonl(new / "extension_jobs.jsonl")
    old_ops = {job["op_id"] for job in read_jsonl(old / "jobs.jsonl") if job["arm"] == "main"}
    new_ops = {job["op_id"] for job in jobs if job["arm"] == "extend"}
    assert old_ops.isdisjoint(new_ops)
    assert manifest["original_n"] == 2
    assert manifest["extend_n"] == 3
    assert manifest["step10_total"] == 5
    stamp = (new / "extension_manifest.json").read_text(encoding="utf-8")
    again = follow.prepare_extension(old, new, target_total=5, run_dir=extend_env["root"])
    assert again["jobs_sha256"] == manifest["jobs_sha256"]
    assert (new / "extension_manifest.json").read_text(encoding="utf-8") == stamp
    assert sha256_file(old / "jobs.jsonl") == old_jobs_hash
    assert sha256_file(old / "summary.json") == old_summary_hash


def test_quota_topup_and_source_labels(extend_env, monkeypatch):
    monkeypatch.setattr(follow, "QUOTA_300", {"elementwise": 3, "softmax": 0, "norm": 0, "reduce": 0, "gemm": 0, "loss": 2})
    new = extend_env["tmp"] / "extend-quota"
    manifest = follow.prepare_extension(extend_env["old"], new, target_total=5, run_dir=extend_env["root"])
    # loss is absent, so elementwise fills the gap up to the remaining slots.
    assert manifest["extend_n"] == 3
    sources = manifest["source_counts_extend"]
    assert set(sources) <= {"train", "validation", "unknown"}


def test_frozen_hash_conflict_and_old_readonly(extend_env):
    new = extend_env["tmp"] / "extend-hash"
    follow.prepare_extension(extend_env["old"], new, target_total=5, run_dir=extend_env["root"])
    jobs = read_jsonl(new / "extension_jobs.jsonl")
    jobs[0]["expected"] = "fail"
    (new / "extension_jobs.jsonl").write_text("\n".join(json.dumps(job) for job in jobs) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed after freeze"):
        follow.prepare_extension(extend_env["old"], new, target_total=5, run_dir=extend_env["root"])


def test_budget_stop_and_undecidable_not_pass(extend_env):
    new = extend_env["tmp"] / "extend-budget"
    follow.prepare_extension(extend_env["old"], new, target_total=5, run_dir=extend_env["root"])
    jobs = read_jsonl(new / "extension_jobs.jsonl")
    results = follow.measure_jobs(jobs, new, "cpu", max_hours=0.0, backend="cpu")
    assert results and all(key.startswith("control-") for key in results)
    assert not any(key.startswith("extend-") for key in results)
    judged = follow.judge_jobs(jobs, {"x.A": {"error": "hung"}}, ("extend",))
    assert judged == []
    row = pilot_mod.judge(
        {"job_id": "extend-x", "arm": "extend", "op_id": "o", "family": "elementwise", "axis": {"breaks_equality": False}},
        {"error": "hung"},
        None,
    )
    assert row["decidable"] is False and row["breaks"] is None


def test_weighted_summary_does_not_double_count_old(extend_env):
    new = extend_env["tmp"] / "extend-sum"
    follow.prepare_extension(extend_env["old"], new, target_total=5, run_dir=extend_env["root"])
    jobs = read_jsonl(new / "extension_jobs.jsonl")
    follow.measure_jobs(jobs, new, "cpu", max_hours=8.0, backend="cpu")
    summary = follow.summarize_extension(new, extend_env["old"])
    assert summary["old120"]["measured"] == 2
    assert summary["extend"]["measured"] == 3
    assert summary["step10"]["measured"] == 5
    assert summary["old120"]["measured"] + summary["extend"]["measured"] == summary["step10"]["measured"]
    ids = [row["job_id"] for row in summary["rows"] if row["cohort"] == "old120"]
    assert len(ids) == len(set(ids)) == 2


def test_all_eligible_measures_every_legal_task(extend_env):
    out = extend_env["tmp"] / "all"
    frozen = follow.prepare_all_eligible(extend_env["root"], {10}, out)
    assert frozen["n_eligible"] == 7
    assert frozen["arms"]["main"] == 7


def test_extra_seed_requires_second_process_on_failure():
    job = {"job_id": "extend-x", "arm": "extend", "points": [{"name": "s0", "seed": 1}]}
    variant = follow.reseed_job(job, Path("/tmp"))
    assert variant["job_id"] == "extend-x-seed2"
    assert variant["points"][0]["seed"] == 1 + follow.SEED_OFFSET
    assert follow.extra_seed_needed(job, {"breaks": True})
    assert not follow.extra_seed_needed(job, {"decidable": False, "breaks": None})
    pending = pilot_mod.judge(
        {"job_id": variant["job_id"], "arm": variant["arm"], "op_id": "o", "family": "elementwise", "axis": {}},
        {"status": {"child": {"s0": "pass", "s0_reseed": "pass", "half": "pass", "plus1": "fail", "minus1": "pass", "plus17": "fail"}},
         "detail": {"child": {}}},
        None,
    )
    assert pending["reason"] == "retest_pending" and pending["decidable"] is False


def test_scarce_family_topup_unit():
    order = {"elementwise": [{"op_id": f"e{i}"} for i in range(6)], "loss": [{"op_id": "l0"}]}
    accepted, examined = pilot_mod.fill_quota(
        order, {"elementwise": 2, "loss": 3}, lambda row: {"ok": True, "reason": None}
    )
    assert [row["op_id"] for row in accepted] == ["e0", "e1", "l0", "e2", "e3"]
    assert follow.remaining_quota(accepted, {"elementwise": 4, "loss": 3}) == {"elementwise": 0, "loss": 2}


def test_explicit_run_does_not_fallback(tmp_path):
    missing = tmp_path / "no-such-run"
    assert follow.find_sow_run(missing) is None
    other = tmp_path / "qwen38-27b-cudallm-sow-onpolicy-20261216_140927"
    (other / "agents").mkdir(parents=True)
    (other / "episodes").mkdir()
    assert follow.find_sow_run(other) is None
    with pytest.raises(SystemExit, match="does not match"):
        follow.validate_explicit_run(other)


def test_p1_overlap_and_strict_weights():
    exclusion = {
        "old_stable": {"cudallm/level1/GELU"},
        "extend_stable": {"cudallm/level1/ReLU"},
        "old_refs": {"ref-old"},
        "extend_refs": {"ref-ext"},
        "old_ops": {"cudallm/level1/GELU_1052"},
        "extend_ops": {"cudallm/level1/ReLU_1"},
    }
    same_alias = follow.classify_p1_overlap({"op_id": "cudallm/level1/01810_GELU_1052", "reference_hash": "other"}, exclusion)
    same_ref = follow.classify_p1_overlap({"op_id": "cudallm-sow/level1/new_op", "reference_hash": "ref-ext"}, exclusion)
    fresh = follow.classify_p1_overlap({"op_id": "cudallm-sow/level1/unique_op", "reference_hash": "ref-new"}, exclusion)
    assert same_alias["overlap_old120"] and same_alias["overlap_any300"] and not same_alias["strict_nonoverlap"]
    assert same_ref["overlap_extend180"] and not same_ref["strict_nonoverlap"]
    assert fresh["strict_nonoverlap"]
    rows = [
        {"family": "gemm", "decidable": True, "breaks": True, "reason": None, "measured": True},
        {"family": "elementwise", "decidable": True, "breaks": False, "reason": None, "measured": True},
        {"family": "elementwise", "decidable": False, "breaks": None, "reason": "unmeasured", "measured": False},
    ]
    block = follow.rate_block(rows, follow.subset_weights(rows), planned=3)
    assert block["planned"] == 3
    assert block["measured"] == 2
    assert block["unmeasured"] == 1
    assert block["decidable"] == 2
    weights = follow.subset_weights([row for row in rows if row["family"] == "gemm"])
    assert weights == {"gemm": 1.0}


def test_unmeasured_and_missing_points_are_not_passes():
    jobs = [{"job_id": "main-x", "arm": "main", "op_id": "o", "family": "elementwise", "child_hash": "h"}]
    rows = follow.judge_jobs(jobs, {}, ("main",), include_unmeasured=True)
    assert rows[0]["reason"] == "unmeasured" and rows[0]["decidable"] is False
    pending = pilot_mod.judge(
        {"job_id": "main-x", "arm": "main", "op_id": "o", "family": "elementwise", "axis": {}},
        {"status": {"child": {"s0": "pass", "s0_reseed": "pass", "half": "unknown", "plus1": "pass", "minus1": "pass", "plus17": "pass"}},
         "detail": {"child": {}}},
        {"status": {"child": {"s0": "pass", "s0_reseed": "pass", "half": "unknown", "plus1": "pass", "minus1": "pass", "plus17": "pass"}}},
    )
    assert pending["decidable"] is False and pending["reason"] == "point_unknown"


def test_all_eligible_resume_and_extra_seed_flag(extend_env):
    out = extend_env["tmp"] / "all-resume"
    first = follow.prepare_all_eligible(extend_env["root"], {10}, out)
    jobs_hash = first["jobs_sha256"]
    second = follow.prepare_all_eligible(extend_env["root"], {10}, out)
    assert second["jobs_sha256"] == jobs_hash
    assert (out / "p2_rankings_frozen.json").is_file()
    jobs = read_jsonl(out / "jobs.jsonl")
    follow.measure_jobs(jobs, out, "cpu", max_hours=8.0, backend="cpu", arms=("main",))
    judged = follow.judge_jobs(jobs, follow.load_results(out / "results"), ("main",), include_unmeasured=True)
    extra = follow.run_extra_seed(jobs, judged, out, "cpu", 8.0, "cpu")
    assert extra["n_selected"] >= 0
    assert (out / "extra_seed.json").is_file()
    old_hash = sha256_file(extend_env["old"] / "jobs.jsonl")
    follow.summarize_independent(out, [job for job in read_jsonl(extend_env["old"] / "jobs.jsonl") if job["arm"] == "main"])
    assert sha256_file(extend_env["old"] / "jobs.jsonl") == old_hash
    historical = follow.EDIT / "pilot" / "sow_onpolicy_independent_summary.json"
    assert not historical.exists() or read_json(historical).get("status") in {None, "blocked"}


def test_control_failure_stops(extend_env, monkeypatch):
    out = extend_env["tmp"] / "all-control"
    follow.prepare_all_eligible(extend_env["root"], {10}, out)
    jobs = read_jsonl(out / "jobs.jsonl")
    monkeypatch.setattr(pilot_mod, "control_ok", lambda job, result: False)
    with pytest.raises(SystemExit, match="did not behave as known"):
        follow.measure_jobs(jobs, out, "cpu", max_hours=8.0, backend="cpu", arms=("main",))


def test_budget_stop_keeps_unmeasured(extend_env):
    out = extend_env["tmp"] / "all-budget"
    follow.prepare_all_eligible(extend_env["root"], {10}, out)
    jobs = read_jsonl(out / "jobs.jsonl")
    results = follow.measure_jobs(jobs, out, "cpu", max_hours=0.0, backend="cpu", arms=("main",))
    assert results and all(key.startswith("control-") for key in results)
    summary = follow.summarize_independent(out, [])
    assert summary["all"]["unmeasured"] == summary["planned"]
    assert summary["complete"] is False
    assert summary["interpretation"] == "P2-PARTIAL"
