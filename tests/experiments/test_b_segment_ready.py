"""Authorization, private hidden shapes, and the historical C1 job list."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.edit_credit import authorization
from experiments.edit_credit import q1b_prepare
from experiments.edit_credit.io_util import read_jsonl
from experiments.edit_credit.run_q2_history import classify_edit, classify_version, select_jobs, smoke_first
from experiments.verification_budget import s_prospective
from experiments.verification_budget.legal_domain import ELEMENT_CAP, numel

EDIT = Path(__file__).resolve().parents[2] / "experiments/edit_credit"
TABLE = """>    | B1 | {b1} | {hours} | x | {who} |
>    | B2 第一批 |  |  | 约 111 卡时 |  |
"""


def test_each_segment_needs_its_own_complete_row():
    filled = TABLE.format(b1="npu:3", hours="8", who="lt 12-24")
    assert authorization.is_authorized("B1", filled)
    assert not authorization.is_authorized("B2 第一批", filled)
    assert not authorization.is_authorized("B1", TABLE.format(b1="npu:3", hours="", who="lt"))
    assert not authorization.is_authorized("B1", TABLE.format(b1="npu:3", hours="8", who=""))
    with pytest.raises(SystemExit):
        authorization.require("B1", "npu:4", filled)
    assert authorization.parse_devices("0-3, npu:8") == {0, 1, 2, 3, 8}


def _public_table(op_id, monkeypatch, tmp_path):
    monkeypatch.setattr(s_prospective, "BENCH", tmp_path)
    monkeypatch.setattr(s_prospective, "published_interface", lambda source: {})
    monkeypatch.setattr(s_prospective.ld, "build_revised_inputs", lambda *a, **k: {"inputs": []})
    (tmp_path / op_id).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / op_id).write_text("x", encoding="utf-8")
    return s_prospective.build_prospective_inputs(op_id, 0)["inputs"]


@pytest.mark.parametrize("op_id", sorted(q1b_prepare.USABLE_27))
def test_hidden_shapes_follow_the_private_seed(op_id, monkeypatch, tmp_path):
    public = _public_table(op_id, monkeypatch, tmp_path)
    old = {json.dumps(row["shape"]) for row in public}
    for seed in ("a", "b", "c"):
        rows = q1b_prepare.redraw_hidden(op_id, public, seed)
        assert rows == q1b_prepare.redraw_hidden(op_id, public, seed)
        for before, after in zip(sorted(public, key=lambda r: r["input_id"]), sorted(rows, key=lambda r: r["input_id"])):
            shapes = after["shape"]
            assert all(numel(shape) <= ELEMENT_CAP for shape in shapes)
            if after["input_id"] == "medium-0":
                assert shapes == before["shape"]
                continue
            assert json.dumps(shapes) not in old
            if "Gemm" in op_id or "Matmul_Dropout" in op_id:
                assert shapes[0][1] == before["shape"][0][1]
            if "Square" in op_id:
                assert len({dim for shape in shapes for dim in shape}) == 1
            if "Batched_matrix" in op_id:
                assert shapes[0][0] == shapes[1][0] and shapes[0][2] == shapes[1][1]
            if "Matrix_vector" in op_id:
                assert shapes[0][1] == shapes[1][0]
            if "RMSNorm" in op_id or "BatchNorm.py" in op_id:
                assert shapes[0][1] == 64
            if "MSELoss" in op_id or "HuberLoss" in op_id:
                assert shapes[0] == shapes[1]
            if "CrossEntropy" in op_id:
                assert shapes[0][0] == shapes[1][0]
                assert after["tensors"][1]["value_range"] == [0, shapes[0][1]]


def test_history_jobs_match_the_q1_ledger():
    jobs = select_jobs(read_jsonl(EDIT / "q1/versions.jsonl"), read_jsonl(EDIT / "q1/edits.jsonl"))
    versions = [job for job in jobs if job["kind"] == "version"]
    edits = [job for job in jobs if job["kind"] == "edit"]
    assert len(versions) == 32
    assert len({job["job_id"] for job in jobs}) == len(jobs)
    assert edits and all(set(job["saved_s0"].values()) != {"fail"} for job in edits)
    assert len(smoke_first(jobs)) == len(jobs)
    assert "gemm" in {job["family"] for job in smoke_first(jobs)[:10]}


def _result(child, parent=None, d=None):
    shapes = list(child)
    record = {"parent": {"status": parent} if parent else {}, "child": {"status": child}, "shapes": shapes, "s0": "s0", "d": d or {}}
    return {"status": {"child": child, "parent": parent or {}}, "detail": {"child": {}}, "record": record}


JOB = {"job_id": "j", "op_id": "o", "family": "norm", "first_pass_kind": "first_version", "child_hash": "c", "parent_hash": "p"}


def test_version_needs_the_same_failure_in_both_sessions():
    good = {"small-0": "pass", "large-0": "pass", "s0": "pass"}
    bad = {**good, "large-0": "fail"}
    assert classify_version(JOB, _result(bad), _result({**good, "large-0": "crash"}))["local_correct"] is True
    assert classify_version(JOB, _result(good), _result(good))["local_correct"] is False
    assert classify_version(JOB, _result(bad), _result(good))["first_pass_decidable"] is False
    # Our checker rejects s0 as well: a verifier disagreement, not a shape effect.
    rejected = {**bad, "s0": "fail"}
    assert classify_version(JOB, _result(rejected), _result(rejected))["first_pass_decidable"] is False


def test_locally_correct_repair_is_positive_on_s0_only():
    parent = {"small-0": "fail", "large-0": "fail", "s0": "unknown"}
    child = {"small-0": "pass", "large-0": "fail", "s0": "unknown"}
    job = {**JOB, "saved_s0": {"parent": "fail", "child": "pass"}}
    row = classify_edit(job, _result(child, parent), _result(child, parent), 0.0)
    assert row["decidable"] and row["u1"] == 0.5
    assert 0 < row["u_star"] < 0.5
