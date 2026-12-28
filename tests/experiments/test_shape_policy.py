"""Frozen shape-point policies: ranking, fallback, and paired metrics."""

from __future__ import annotations

from experiments.edit_credit.shape_policy import (
    FIXED_BOUNDARY_ORDER,
    analyze,
    analyze_split,
    decide_method,
    detected,
    extract_features,
    random_recall,
    rank_structure,
    select_points,
)


POW2_KERNEL = '''
import triton
import triton.language as tl

@triton.jit
def k(x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    tl.load(x_ptr + offs, mask=mask)

def forward(x):
    N = x.shape[-1]
    BLOCK = triton.next_power_of_2(N)
'''

HARDCODE_KERNEL = '''
class ModelNew:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs
    def forward(self, x):
        BLOCK = 1024
        return x[:, : self.num_inputs]
'''


def test_pow2_kernel_prefers_boundary_crossings():
    features = extract_features(POW2_KERNEL, 128)
    assert features["has_pow2"] and features["has_mask"] and not features["fallback"]
    ranking = rank_structure(128, features)
    assert ranking["order"][0] in {"plus1", "plus17"}
    assert set(ranking["order"]) == {"half", "plus1", "minus1", "plus17"}


def test_unparsed_code_falls_back_to_fixed_boundary():
    features = extract_features("not python {{{", 32)
    ranking = rank_structure(32, features)
    assert ranking["fallback"] is True
    assert ranking["order"] == list(FIXED_BOUNDARY_ORDER)


def test_random_expectation_and_k_budgets():
    failed = ["plus17"]
    assert random_recall(failed, 1) == 0.25
    assert random_recall(failed, 2) == 0.5
    assert select_points("FIXED-SCALE", 2) == [("half", "plus1")]
    assert select_points("FIXED-BOUNDARY", 2) == [("plus17", "plus1")]
    ranking = {"order": ["minus1", "half", "plus1", "plus17"]}
    assert select_points("STRUCTURE", 2, ranking) == [("minus1", "half")]
    assert detected(failed, ("plus17", "plus1"))


def test_hardcoded_axis_is_visible_without_labels():
    features = extract_features(HARDCODE_KERNEL, 1024)
    assert features["hardcoded_axis"] or 1024 in features["block_consts"] or 1024 in features["int_consts"]


def test_confirmation_gate_needs_twenty_failures():
    rows = []
    rankings = {}
    for index in range(8):
        job_id = f"j{index}"
        rows.append({
            "job_id": job_id,
            "family": "elementwise",
            "decidable": True,
            "breaks": True,
            "failed_points": ["plus17"],
            "status": {point: "fail" if point == "plus17" else "pass" for point in ("half", "plus1", "minus1", "plus17")},
        })
        rankings[job_id] = {"order": list(FIXED_BOUNDARY_ORDER)}
    report = analyze_split(rows, rankings, "tiny")
    assert report["low_power"] is True
    assert decide_method(report, None) == "HOLD-METHOD"


def test_analyze_uses_precomputed_row_ranking(tmp_path):
    rows = [{
        "job_id": "ext-1",
        "family": "elementwise",
        "decidable": True,
        "breaks": True,
        "failed_points": ["minus1"],
        "status": {point: "fail" if point == "minus1" else "pass" for point in ("half", "plus1", "minus1", "plus17")},
        "ranking": {"order": ["minus1", "half", "plus1", "plus17"], "fallback": False},
    }]
    payload = analyze([], rows, None, {"tasks": [], "policies": {}}, tmp_path / "analysis.json")
    structure = payload["confirmation"]["by_k"]["1"]["policies"]["STRUCTURE"]["recall"]
    boundary = payload["confirmation"]["by_k"]["1"]["policies"]["FIXED-BOUNDARY"]["recall"]
    assert structure == 1.0
    assert boundary == 0.0
