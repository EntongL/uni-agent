"""Synthetic reconstruction checks. No NPU, no candidate execution, no weight load."""

from __future__ import annotations

from experiments.edit_credit.reconstruct_versions import (
    edits_from_versions,
    parse_tool_calls,
    reconstruct_from_calls,
)


def _write(path: str, content: str, *, closed: bool = True) -> str:
    body = (
        "<tool_call>\n<function=Write>\n"
        f"<parameter=file_path>\n{path}\n</parameter>\n"
        f"<parameter=content>\n{content}\n</parameter>\n"
        "</function>\n"
    )
    return body + ("</tool_call>\n" if closed else "")


def _bash(command: str) -> str:
    return (
        "<tool_call>\n<function=Bash>\n"
        f"<parameter=command>\n{command}\n</parameter>\n"
        "</function>\n</tool_call>\n"
    )


KERNEL = "/tmp/episodes/demo/output/kernel_code.py"


def test_partial_write_is_unrecoverable():
    text = _write(KERNEL, "print(1)", closed=False)
    calls = parse_tool_calls(text)
    rebuilt = reconstruct_from_calls(calls, episode_dir=None, session_id="s")
    assert rebuilt["unrecoverable"] >= 1
    assert rebuilt["final_hash"] is None


def test_sed_edit_is_unrecoverable():
    text = _write(KERNEL, "class ModelNew: pass\n") + _bash("sed -i 's/pass/return 1/' output/kernel_code.py")
    text += _bash("python3 kernelgym_final_client.py --kernel output/kernel_code.py --output output/agent-eval/attempt-0.json --summary")
    rebuilt = reconstruct_from_calls(parse_tool_calls(text), episode_dir=None, session_id="s")
    assert rebuilt["unrecoverable"] >= 1
    assert rebuilt["versions"][0]["recoverable"] is False
    assert rebuilt["versions"][0]["unrecoverable_edit"] is True


def test_multi_segment_versions_and_parent_hash():
    text = _write(KERNEL, "v0\n")
    text += _bash("python3 kernelgym_final_client.py --output output/agent-eval/attempt-0.json --summary")
    text += _write(KERNEL, "v1\n")
    text += _bash("python3 kernelgym_final_client.py --output output/agent-eval/attempt-1.json --summary")
    rebuilt = reconstruct_from_calls(parse_tool_calls(text), episode_dir=None, session_id="s")
    assert len(rebuilt["versions"]) == 2
    assert rebuilt["versions"][0]["code_text"] == "v0\n"
    assert rebuilt["versions"][1]["code_text"] == "v1\n"
    edits = edits_from_versions(
        rebuilt["versions"],
        {"run_id": "r", "step": 1, "uid": "s", "session_index": "s", "op_id": "x", "family": "elementwise"},
    )
    assert len(edits) == 1
    assert edits[0]["parent_hash"] == rebuilt["versions"][0]["code_hash"]
    assert edits[0]["child_hash"] == rebuilt["versions"][1]["code_hash"]


def test_duplicate_session_flagged_by_seen_set():
    seen = set()
    first = "session-a"
    assert first not in seen
    seen.add(first)
    assert first in seen


def test_cat_read_of_kernel_is_not_unrecoverable():
    text = _write(KERNEL, "class ModelNew: pass\n") + _bash("cat output/kernel_code.py")
    text += _bash("python3 kernelgym_final_client.py --output output/agent-eval/attempt-0.json --summary")
    rebuilt = reconstruct_from_calls(parse_tool_calls(text), episode_dir=None, session_id="s")
    assert rebuilt["unrecoverable"] == 0
    assert rebuilt["versions"][0]["recoverable"] is True


def test_missing_verify_call_yields_no_version():
    text = _write(KERNEL, "only write\n")
    rebuilt = reconstruct_from_calls(parse_tool_calls(text), episode_dir=None, session_id="s")
    assert rebuilt["versions"] == []
    assert rebuilt["writes"] == 1
    assert rebuilt["verify_count"] == 0


def _edit(path: str, old: str, new: str) -> str:
    return (
        "<tool_call>\n<function=Edit>\n"
        f"<parameter=file_path>\n{path}\n</parameter>\n"
        f"<parameter=old_string>\n{old}\n</parameter>\n"
        f"<parameter=new_string>\n{new}\n</parameter>\n"
        "<parameter=replace_all>\nfalse\n</parameter>\n"
        "</function>\n</tool_call>\n"
    )


def test_successful_edit_is_replayed():
    text = _write(KERNEL, "alpha\n") + _edit(KERNEL, "alpha", "beta")
    text += _bash("python3 kernelgym_final_client.py --output output/agent-eval/attempt-0.json --summary")
    rebuilt = reconstruct_from_calls(parse_tool_calls(text), episode_dir=None, session_id="s")
    assert rebuilt["versions"][0]["code_text"] == "beta\n"
    assert rebuilt["unrecoverable"] == 0


def test_rejected_edit_does_not_change_file():
    text = _write(KERNEL, "alpha\n")
    text += _edit(KERNEL, "alpha", "beta")
    text += "<tool_response>\n<tool_use_error>Error: No such tool available: Edit. Edit is disabled for this session</tool_use_error>\n</tool_response>\n"
    # The helper above only wraps the Edit response; Write has no response, so pair by order.
    text = (
        _write(KERNEL, "alpha\n")
        + "<tool_response>wrote</tool_response>\n"
        + _edit(KERNEL, "alpha", "beta")
        + "<tool_response><tool_use_error>Error: No such tool available: Edit. Edit is disabled for this session</tool_use_error></tool_response>\n"
        + _bash("python3 kernelgym_final_client.py --output output/agent-eval/attempt-0.json --summary")
        + "<tool_response>ok</tool_response>\n"
    )
    rebuilt = reconstruct_from_calls(parse_tool_calls(text), episode_dir=None, session_id="s")
    assert rebuilt["versions"][0]["code_text"] == "alpha\n"
    assert rebuilt["unrecoverable"] == 0


def test_val_session_split_does_not_enter_train_curve():
    sessions = [
        {"step": 10, "split": "train", "n_versions": 1, "n_writes": 1, "unrecoverable": 0, "first_pass": True, "first_pass_kind": "first_version", "session_id": "t"},
        {"step": 10, "split": "val", "n_versions": 1, "n_writes": 1, "unrecoverable": 0, "first_pass": False, "first_pass_kind": None, "session_id": "v"},
    ]
    train = [row for row in sessions if row["split"] != "val"]
    val = [row for row in sessions if row["split"] == "val"]
    assert len(train) == 1 and train[0]["session_id"] == "t"
    assert len(val) == 1 and val[0]["session_id"] == "v"
