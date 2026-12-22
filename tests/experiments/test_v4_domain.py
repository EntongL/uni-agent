"""Legal-domain regressions required before any v4 candidate timing."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.verification_budget.legal_domain import (
    ELEMENT_CAP,
    assert_revision_invariants,
    build_revised_inputs,
    dynamic_prompt_evidence,
    numel,
    shown_domain_covers,
    source_declares_fixed_get_inputs,
)
from experiments.verification_budget.p2_followup import select_primary_group
from experiments.verification_budget.v4_precheck import build_inputs, published_interface

BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")
CONTRACTS = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec/p0/contracts.jsonl")


def _contracts():
    rows = [json.loads(line) for line in CONTRACTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if row["role"] in {"pilot", "screen"}]


def test_old_generator_still_shows_the_registered_defects():
    gemm = (BENCH / "level3/4_Gemm_Add_ReLU.py").read_text(encoding="utf-8")
    inputs, _meta = build_inputs(published_interface(gemm), 0)
    kept = [row["input_id"] for row in inputs if row["shape"] == [[row["shape"][0][0], 8192]]]
    assert kept == ["medium-0", "medium-3"]
    swish = (BENCH / "level1/6_Swish.py").read_text(encoding="utf-8")
    swish_inputs, _meta = build_inputs(published_interface(swish), 1)
    medium = next(row["shape"] for row in swish_inputs if row["input_id"] == "medium-0")
    large = next(row["shape"] for row in swish_inputs if row["input_id"] == "large-0")
    assert medium == large
    scalar = (BENCH / "level1/1_Matrix_scalar_multiplication.py").read_text(encoding="utf-8")
    scalar_inputs, _meta = build_inputs(published_interface(scalar), 2)
    over = [row["input_id"] for row in scalar_inputs if numel(row["shape"][0]) > ELEMENT_CAP]
    assert len(over) == 4


def test_revised_domain_covers_every_pilot_and_screen_operator():
    for index, contract in enumerate(_contracts()):
        source = (BENCH / contract["op_id"]).read_text(encoding="utf-8")
        assert source_declares_fixed_get_inputs(source)
        revised = build_revised_inputs(contract["op_id"], published_interface(source), index)
        assert_revision_invariants(contract["op_id"], revised)
        assert len({row["input_id"] for row in revised["inputs"]}) == 12
        assert revised["anchor"]["role"] == "correctness_anchor"
        if contract["op_id"].endswith("1_Matrix_scalar_multiplication.py"):
            assert revised["inputs"][0]["tensors"][-1]["value"] == 3.14
        if contract["op_id"].endswith("30_HingeLoss.py"):
            for row in revised["inputs"]:
                assert row["tensors"][0]["shape"] == row["tensors"][1]["shape"]
        assert revised["anchor"]["role"] != "performance"


def test_reference_text_covers_redrawn_points_except_hinge():
    swish = (BENCH / "level1/6_Swish.py").read_text(encoding="utf-8")
    covered = shown_domain_covers("level1/6_Swish.py", swish)
    assert covered["covered"] is True
    assert "any shape" in covered["reference_markers"]
    hinge = (BENCH / "level1/30_HingeLoss.py").read_text(encoding="utf-8")
    changed = shown_domain_covers("level1/30_HingeLoss.py", hinge)
    assert changed["covered"] is False
    gemm = (BENCH / "level3/4_Gemm_Add_ReLU.py").read_text(encoding="utf-8")
    assert shown_domain_covers("level3/4_Gemm_Add_ReLU.py", gemm)["covered"] is True


def test_primary_group_follows_trainer_row_not_reward():
    early = {"status": "complete", "uid": "early", "members": [{"row": 31, "score": 0.0}, {"row": 32, "score": 0.0}]}
    late = {"status": "complete", "uid": "late", "members": [{"row": 70, "score": 1.0}, {"row": 143, "score": 1.0}]}
    chosen = select_primary_group([late, early])
    assert chosen["uid"] == "early"


def test_prompt_without_a_shape_list_is_not_dynamic_evidence():
    text = (
        "生成 Triton-Ascend 框架的算子。\n"
        "Read the episode instructions and reference. Do not load .claude/skills.\n"
    )
    assert dynamic_prompt_evidence(text)["dynamic_requirement_seen"] is False
    seen = dynamic_prompt_evidence("必须通过 get_input_groups 的多种 shape")
    assert seen["dynamic_requirement_seen"] is True
