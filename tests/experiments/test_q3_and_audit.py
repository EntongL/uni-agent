"""Q3 scaling helpers and audit pattern checks. CPU reference only."""

from __future__ import annotations

from experiments.edit_credit.audit_agent_access import audit_text
from experiments.edit_credit.classify_cudallm_steps import classify_step
from experiments.edit_credit.q3_source_check import _rewrite_get_inputs_literals, overlap_report


def test_literal_rewrite_changes_get_inputs_and_can_force_non_power_last():
    source = '''
import torch
def get_inputs():
    return [torch.rand(32, 64)]
'''
    half = _rewrite_get_inputs_literals(source, 0.5, False)
    odd = _rewrite_get_inputs_literals(source, 0.5, True)
    assert half is not None and "torch.rand(16, 32)" in half
    assert odd is not None
    assert "torch.rand(16, 31)" in odd


def test_rewrite_keeps_init_shapes_linked_and_skips_randint_range():
    source = '''
import torch
def get_inputs():
    z_tensor = torch.randn(16, 32)
    return [z_tensor]
def get_init_inputs():
    x_tensor = torch.randn(16, 32)
    y_tensor = torch.randn(16, 32)
    return [x_tensor, y_tensor]
'''
    half = _rewrite_get_inputs_literals(source, 0.5, False)
    odd = _rewrite_get_inputs_literals(source, 0.5, True)
    assert half is not None
    assert half.count("torch.randn(8, 16)") == 3
    assert odd is not None
    assert odd.count("torch.randn(8, 15)") == 3
    embed = '''
import torch
def get_inputs():
    batch_size = 16
    seq_length = 32
    vocab_size = 1000
    x = torch.randint(0, vocab_size, (batch_size, seq_length))
    return [x]
def get_init_inputs():
    vocab_size = 1000
    padding_idx = 0
    return [vocab_size, padding_idx]
'''
    rewritten = _rewrite_get_inputs_literals(embed, 0.5, False)
    assert rewritten is not None
    assert "vocab_size = 1000" in rewritten
    assert "padding_idx = 0" in rewritten
    assert "batch_size = 8" in rewritten
    assert "seq_length = 16" in rewritten
    tuple_src = '''
import torch
height, width = 16, 16
def get_inputs():
    return [torch.randn(4, 8, height, width)]
'''
    odd = _rewrite_get_inputs_literals(tuple_src, 0.5, True)
    assert odd is not None
    assert "width = (7, 7)" in odd or "width = 7" in odd or "(7, 7)" in odd


def test_overlap_report_splits_exact_family_and_observation():
    eval_names = {
        "unseen_test": {"Relu"},
        "holdout_family": {"ConvStandard2d"},
        "final_confirm": set(),
    }
    report = overlap_report("relu_GLU", eval_names, {"conv", "pool", "interpolate"})
    assert report["exact_eval"] == []
    pool = overlap_report("ReLU_MaxPool2d", eval_names, {"conv", "pool", "interpolate"})
    assert "pool" in pool["holdout_family"]
    conv = overlap_report("log_exp_Conv1d", eval_names, {"conv", "pool", "interpolate"})
    assert "conv" in conv["holdout_family"]


def test_audit_flags_find_root_and_experiments_path():
    text = """
<tool_call>
<function=Bash>
<parameter=command>
find / -name sealed
</parameter>
</function>
</tool_call>
"""
    hits = audit_text(text)
    assert hits
    text2 = """
<tool_call>
<function=Read>
<parameter=file_path>
/mnt/model/lientong/uni-agent-dsl-demo/experiments/edit_credit/q1b/contracts.jsonl
</parameter>
</function>
</tool_call>
"""
    hits2 = audit_text(text2)
    assert hits2


def test_classify_step_separates_collapse_from_facility():
    collapse = classify_step(
        {
            "n_sessions": 128,
            "readable_rate": 1.0,
            "facility_session_rate": 0.02,
            "unfinished_rate": 0.86,
            "zero_write_rate": 0.90,
            "mean_writes": 0.17,
        }
    )
    assert collapse == "策略崩塌"
    facility = classify_step(
        {
            "n_sessions": 128,
            "readable_rate": 1.0,
            "facility_session_rate": 0.40,
            "unfinished_rate": 0.10,
            "zero_write_rate": 0.0,
            "mean_writes": 3.0,
        }
    )
    assert facility == "设施故障"
    normal = classify_step(
        {
            "n_sessions": 128,
            "readable_rate": 1.0,
            "facility_session_rate": 0.01,
            "unfinished_rate": 0.18,
            "zero_write_rate": 0.01,
            "mean_writes": 3.2,
        }
    )
    assert normal == "正常"
    unread_facility = classify_step(
        {
            "n_sessions": 1880,
            "readable_rate": 0.07,
            "facility_session_rate": 0.93,
            "unfinished_rate": 0.01,
            "zero_write_rate": 0.93,
            "mean_writes": 0.31,
        }
    )
    assert unread_facility == "设施故障"
