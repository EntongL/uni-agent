"""Reconstruct parent/child kernel versions from saved trajectories.

A-segment only: decode token ids with the run tokenizer, replay Write calls,
and read saved KernelGYM verdicts. Does not execute candidate code or load
model weights.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.edit_credit.io_util import (  # noqa: E402
    sha256_bytes,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
    write_jsonl,
)

EDIT = Path(__file__).resolve().parent
CODE_STORE = Path("/mnt/model/lientong/v4_runs/edit_credit_q1_code")
TOKENIZER_DIR = Path("/mnt/model/models/Qwen3.8-27B")
PROD_ROOT = Path("/mnt/model/linkst/ascend-rl/uni-agent/var/runs")
V4_SRC = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec")
VAL_PARQUET = Path(
    "/mnt/model/linkst/ascend-rl/uni-agent/var/datasets/"
    "benchmark-cudaLLM-full-split-20261124/validation-sampled160.parquet"
)
USABLE_27 = {
    "level1/6_Swish.py",
    "level1/21_Max_reduction_over_a_dimension.py",
    "level1/10_FrobeniusNorm_.py",
    "level3/4_Gemm_Add_ReLU.py",
    "level3/6_Matmul_Dropout_Softmax.py",
    "level1/5_Tanh.py",
    "level1/24_Min_reduction_over_a_dimension.py",
    "level1/28_MSELoss.py",
    "level2/9_RMSNorm_.py",
    "level1/9_LogSoftmax.py",
    "level1/26_cumprod.py",
    "level3/3_Gemm_BatchNorm_GELU_ReLU.py",
    "level1/1_Matrix_scalar_multiplication.py",
    "level1/23_Argmin_over_a_dimension.py",
    "level1/29_HuberLoss.py",
    "level1/11_L1Norm_.py",
    "level1/8_Softmax.py",
    "level2/4_Matrix_vector_multiplication_.py",
    "level1/4_Sigmoid.py",
    "level1/20_Mean_reduction_over_a_dimension.py",
    "level2/10_CrossEntropyLoss.py",
    "level2/7_BatchNorm.py",
    "level2/3_Batched_matrix_multiplication.py",
    "level1/2_ReLU.py",
    "level1/22_Argmax_over_a_dimension.py",
    "level1/12_L2Norm_.py",
    "level2/1_Square_matrix_multiplication_.py",
}

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.S)
FUNC_RE = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>]+)>\n?(.*?)</parameter>", re.S)
EPISODE_RE = re.compile(r"/(?:episodes|uni-agent-triton-episodes)/([^/\s]+)")
ATTEMPT_RE = re.compile(r"attempt-(\d+)\.json")
VERIFY_RE = re.compile(r"kernelgym_final_client\.py|verify_once\.sh|--summary")
TASK_OP_RE = re.compile(r"Triton operator task (\S+) produced")
EDIT_FAIL_RE = re.compile(
    r"No such tool available|Edit is disabled|tool_use_error|<tool_use_error>|Error:",
    re.I,
)
SED_RE = re.compile(
    r"(?:sed\s+-i|perl\s+-i)\b.*kernel_code\.py|"
    r"(?:tee|cp|mv|install)\b.*kernel_code\.py|"
    r"(?:cat|python3?|ruby)\b.*(?:>|>>)\s*\S*kernel_code\.py|"
    r"open\([^)]*kernel_code\.py[^)]*['\"]w|"
    r"kernel_code\.py['\"].*(?:write|replace)|"
    r"Path\([^)]*kernel_code\.py[^)]*\)\.write",
    re.S,
)
FAMILY_RULES = (
    ("gemm", ("matmul", "gemm", "bmm", "linear", "conv")),
    ("softmax", ("softmax", "logsoftmax")),
    ("norm", ("norm", "batchnorm", "layernorm", "rmsnorm")),
    ("loss", ("loss", "nll", "crossentropy")),
    ("reduce", ("sum", "mean", "max", "min", "argmax", "argmin", "prod")),
    ("scan", ("cumsum", "cumprod", "scan")),
    ("elementwise", ("relu", "sigmoid", "tanh", "gelu", "swish", "add", "mul")),
)


def family_of(op_id: str) -> str:
    text = op_id.lower()
    for family, keys in FAMILY_RULES:
        if any(key in text for key in keys):
            return family
    if op_id.startswith("level3/"):
        return "gemm"
    if op_id.startswith("level2/"):
        return "fusion"
    return "elementwise"


def normalize_param(value: str) -> str:
    # Tool XML wraps values as <parameter>\nVALUE\n</parameter>.
    if value.endswith("\n"):
        return value[:-1]
    return value


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    responses = TOOL_RESP_RE.findall(text or "")
    for index, block in enumerate(TOOL_CALL_RE.findall(text or "")):
        func_match = FUNC_RE.search(block)
        if not func_match:
            calls.append(
                {
                    "index": index,
                    "name": "unknown",
                    "params": {},
                    "raw": block,
                    "partial": True,
                    "response": responses[index] if index < len(responses) else None,
                }
            )
            continue
        name = func_match.group(1).strip()
        body = func_match.group(2)
        params = {key.strip(): normalize_param(value) for key, value in PARAM_RE.findall(body)}
        partial = False
        if name == "Write":
            if "file_path" not in params or "content" not in params:
                partial = True
            elif "content" in params and "</parameter>" not in body:
                partial = True
        calls.append(
            {
                "index": index,
                "name": name,
                "params": params,
                "raw": block,
                "partial": partial,
                "response": responses[index] if index < len(responses) else None,
            }
        )
    # Truncated final call without closing tag.
    if "<tool_call>" in (text or "") and (text or "").count("<tool_call>") > (text or "").count("</tool_call>"):
        tail = (text or "").rsplit("<tool_call>", 1)[-1]
        func_match = FUNC_RE.search(tail) or re.search(r"<function=([^>]+)>", tail)
        name = func_match.group(1).strip() if func_match else "unknown"
        params = {key.strip(): normalize_param(value) for key, value in PARAM_RE.findall(tail)}
        calls.append(
            {
                "index": len(calls),
                "name": name,
                "params": params,
                "raw": tail,
                "partial": True,
                "response": None,
            }
        )
    return calls


def is_kernel_path(path: str) -> bool:
    return str(path).rstrip().endswith("kernel_code.py")


def bash_mutates_kernel(command: str) -> bool:
    return bool(SED_RE.search(command or ""))


def bash_is_verify(command: str) -> bool:
    return bool(VERIFY_RE.search(command or ""))


def edit_failed(response: str | None) -> bool:
    if not response:
        return False
    return bool(EDIT_FAIL_RE.search(response))


def apply_edit(current: str, params: dict) -> tuple[str | None, str | None]:
    old = params.get("old_string")
    new = params.get("new_string")
    if old is None or new is None:
        return None, "edit_missing_strings"
    replace_all = str(params.get("replace_all", "false")).strip().lower() in {"1", "true", "yes"}
    count = current.count(old)
    if count == 0:
        return None, "edit_old_string_missing"
    if count > 1 and not replace_all:
        return None, "edit_old_string_not_unique"
    if replace_all:
        return current.replace(old, new), None
    return current.replace(old, new, 1), None


def episode_from_text(text: str) -> str | None:
    match = EPISODE_RE.search(text or "")
    return match.group(1) if match else None


def op_from_episode(episode_id: str | None) -> str | None:
    if not episode_id:
        return None
    stem = episode_id.rsplit("-", 1)[0]
    if stem.startswith("cudallm_"):
        rest = stem[len("cudallm_") :]
        if rest.startswith("level"):
            level, _, name = rest.partition("_")
            return f"cudallm/{level}/{name}"
    if stem.startswith("cudallm-sow_"):
        rest = stem[len("cudallm-sow_") :]
        if rest.startswith("level"):
            level, _, name = rest.partition("_")
            return f"cudallm-sow/{level}/{name}"
    if stem.startswith("level"):
        return stem.replace("_", "/", 1) + ("" if stem.endswith(".py") else ".py")
    return stem


def normalize_op_id(op_id: str | None) -> str:
    if not op_id:
        return "unknown"
    text = op_id.strip()
    if text.startswith("level") and not text.endswith(".py"):
        return text + ".py"
    return text


def load_attempt(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return {
        "compiled": payload.get("compiled"),
        "correctness": payload.get("correctness"),
        "decoy_kernel": payload.get("decoy_kernel"),
        "speedup": payload.get("speedup"),
        "status": payload.get("status"),
        "error_code": payload.get("error_code"),
        "path": str(path),
    }


def reconstruct_from_calls(
    calls: list[dict],
    *,
    episode_dir: Path | None,
    session_id: str,
) -> dict:
    current = None
    current_hash = None
    versions = []
    writes = 0
    unrecoverable = 0
    verify_count = 0
    missing_verify_file = 0
    notes = []
    for call in calls:
        name = call["name"]
        params = call["params"]
        if name == "Write" and is_kernel_path(params.get("file_path", "")):
            writes += 1
            if call.get("partial") or "content" not in params:
                unrecoverable += 1
                notes.append({"call": call["index"], "reason": "partial_write"})
                current = None
                current_hash = None
                continue
            content = params["content"]
            current = content
            current_hash = sha256_text(content)
            continue
        if name == "Edit" and is_kernel_path(params.get("file_path", "")):
            if call.get("partial"):
                unrecoverable += 1
                notes.append({"call": call["index"], "reason": "partial_edit"})
                current = None
                current_hash = None
                continue
            if edit_failed(call.get("response")):
                notes.append({"call": call["index"], "reason": "edit_rejected"})
                continue
            if current is None:
                unrecoverable += 1
                notes.append({"call": call["index"], "reason": "edit_without_base"})
                continue
            updated, reason = apply_edit(current, params)
            if updated is None:
                unrecoverable += 1
                notes.append({"call": call["index"], "reason": reason or "unrecoverable_edit"})
                current = None
                current_hash = None
                continue
            current = updated
            current_hash = sha256_text(current)
            continue
        if name == "Bash":
            command = params.get("command", "")
            if bash_mutates_kernel(command) and not bash_is_verify(command):
                unrecoverable += 1
                notes.append({"call": call["index"], "reason": "unrecoverable_edit", "command": command[:200]})
                current = None
                current_hash = None
                continue
            if bash_is_verify(command):
                attempt_match = ATTEMPT_RE.search(command)
                attempt_idx = int(attempt_match.group(1)) if attempt_match else verify_count
                verdict = None
                if episode_dir is not None:
                    verdict = load_attempt(episode_dir / "output/agent-eval" / f"attempt-{attempt_idx}.json")
                    if verdict is None:
                        missing_verify_file += 1
                recoverable = current is not None and current_hash is not None
                versions.append(
                    {
                        "version_index": len(versions),
                        "code_hash": current_hash,
                        "code_text": current,
                        "source": "write" if recoverable else "unrecoverable",
                        "verified_in_episode": verdict is not None,
                        "episode_verdict": verdict,
                        "recoverable": recoverable,
                        "attempt_index": attempt_idx,
                        "tool_index": call["index"],
                        "unrecoverable_edit": not recoverable,
                    }
                )
                verify_count += 1
    return {
        "session_id": session_id,
        "versions": versions,
        "writes": writes,
        "unrecoverable": unrecoverable,
        "verify_count": verify_count,
        "missing_verify_file": missing_verify_file,
        "notes": notes,
        "final_hash": current_hash,
        "final_text": current,
    }


def edits_from_versions(versions: list[dict], meta: dict) -> list[dict]:
    rows = []
    prev = None
    for version in versions:
        parent_hash = None if prev is None else prev.get("code_hash")
        same = parent_hash is not None and parent_hash == version.get("code_hash")
        parent_ok = bool(prev and (prev.get("episode_verdict") or {}).get("correctness") is True)
        child_ok = (version.get("episode_verdict") or {}).get("correctness") is True
        parent_compiled = None if prev is None else (prev.get("episode_verdict") or {}).get("compiled")
        child_compiled = (version.get("episode_verdict") or {}).get("compiled")
        both_compiled = parent_compiled is True and child_compiled is True
        if prev is None:
            kind = "first_version"
        elif same:
            kind = "same_hash"
        elif parent_ok and child_ok:
            kind = "optimize"
        elif (not parent_ok) and child_ok:
            kind = "repair"
        else:
            kind = "other"
        if prev is not None:
            rows.append(
                {
                    **meta,
                    "edit_index": len(rows),
                    "parent_hash": parent_hash,
                    "child_hash": version.get("code_hash"),
                    "parent_version": prev.get("version_index"),
                    "child_version": version.get("version_index"),
                    "same_hash": same,
                    "both_compiled": both_compiled,
                    "kind": kind,
                    "parent_correct": parent_ok,
                    "child_correct": child_ok,
                    "recoverable": bool(prev.get("recoverable") and version.get("recoverable")),
                }
            )
        prev = version
    return rows


def first_pass_info(versions: list[dict]) -> dict:
    first = None
    for version in versions:
        verdict = version.get("episode_verdict") or {}
        if verdict.get("correctness") is True and verdict.get("decoy_kernel") is not True:
            first = version
            break
    if first is None:
        return {"first_pass": False, "first_pass_kind": None, "first_pass_version": None}
    kind = "first_version" if first["version_index"] == 0 else "later_repair"
    return {"first_pass": True, "first_pass_kind": kind, "first_pass_version": first["version_index"]}


class TokenizerHolder:
    def __init__(self, path: Path):
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        from transformers import AutoTokenizer

        self.path = path
        self.tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
        self.hashes = {
            name: sha256_file(path / name)
            for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
            if (path / name).exists()
        }

    def decode_npz(self, path: Path) -> str:
        import numpy as np

        payload = np.load(path)
        chunks = []
        index = 0
        while f"traj{index}_response_ids" in payload.files:
            ids = payload[f"traj{index}_response_ids"].tolist()
            chunks.append(self.tok.decode(ids, skip_special_tokens=False))
            index += 1
        if not chunks and "traj0_prompt_ids" in payload.files:
            ids = payload["traj0_prompt_ids"].tolist()
            if "traj0_response_ids" in payload.files:
                ids = ids + payload["traj0_response_ids"].tolist()
            chunks.append(self.tok.decode(ids, skip_special_tokens=False))
        return "\n".join(chunks)


def iter_sessions(run_dir: Path):
    agents = run_dir / "agents"
    if not agents.exists():
        return
    for step_dir in sorted(agents.glob("step_*"), key=lambda p: int(p.name.split("_")[1])):
        step = int(step_dir.name.split("_")[1])
        for session_dir in sorted(step_dir.iterdir()):
            if session_dir.is_dir():
                yield step, session_dir


def load_val_ids() -> set[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return set()
    if not VAL_PARQUET.exists():
        return set()
    table = pq.read_table(VAL_PARQUET)
    ids = set()
    for row in table.to_pylist():
        extra = row.get("extra_info") or {}
        inst = extra.get("instance_id")
        if inst:
            ids.add(inst)
    return ids


def save_code(code_dir: Path, text: str | None, digest: str | None) -> str | None:
    if not text or not digest:
        return None
    path = code_dir / f"{digest}.py"
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    return str(path)


def process_session(
    *,
    tokenizer: TokenizerHolder | None,
    decoded_text: str | None,
    session_dir: Path,
    run_id: str,
    step: int,
    layer: str,
    episode_root: Path | None,
    code_dir: Path,
    val_ids: set[str],
    seen_sessions: set[str],
    episode_index: dict[str, Path] | None = None,
) -> dict:
    session_id = session_dir.name
    duplicate = session_id in seen_sessions
    seen_sessions.add(session_id)
    npz = session_dir / "trajectory.npz"
    traj_json = session_dir / "trajectory.json"
    text = decoded_text
    decode_ok = False
    if text is None and tokenizer is not None and npz.exists():
        try:
            text = tokenizer.decode_npz(npz)
            decode_ok = True
        except Exception as exc:  # noqa: BLE001
            text = ""
            decode_ok = False
            decode_error = str(exc)
        else:
            decode_error = None
    else:
        decode_error = None if text is not None else "missing_npz"
        decode_ok = text is not None
    calls = parse_tool_calls(text or "")
    episode_id = episode_from_text(text or "")
    episode_dir = None
    if episode_id:
        if episode_index and episode_id in episode_index:
            episode_dir = episode_index[episode_id]
        elif episode_root is not None:
            candidate = episode_root / episode_id
            if candidate.exists():
                episode_dir = candidate
    rebuilt = reconstruct_from_calls(calls, episode_dir=episode_dir, session_id=session_id)
    op_id = normalize_op_id(op_from_episode(episode_id))
    task_log = session_dir / "task.log"
    if task_log.exists():
        match = TASK_OP_RE.search(task_log.read_text(encoding="utf-8", errors="replace"))
        if match:
            op_id = normalize_op_id(match.group(1))
    split = "unknown"
    if op_id in val_ids:
        split = "val"
    elif op_id != "unknown":
        split = "train"
    # Align final hash with saved kernel if present.
    saved_final = None
    if episode_dir is not None and (episode_dir / "output/kernel_code.py").exists():
        saved_final = sha256_file(episode_dir / "output/kernel_code.py")
    kernel_attempts = []
    if episode_dir is not None and (episode_dir / "final-eval").exists():
        kernel_attempts = sorted(p.name for p in (episode_dir / "final-eval").glob("kernel-attempt-*.py"))
    versions_out = []
    parent_hash = None
    for version in rebuilt["versions"]:
        code_path = save_code(code_dir, version.get("code_text"), version.get("code_hash"))
        row = {
            "run_id": run_id,
            "step": step,
            "uid": session_id,
            "session_index": session_id,
            "op_id": op_id,
            "family": family_of(op_id),
            "version_index": version["version_index"],
            "code_hash": version.get("code_hash"),
            "code_path": code_path,
            "parent_hash": parent_hash,
            "source": version.get("source"),
            "verified_in_episode": version.get("verified_in_episode"),
            "episode_verdict": version.get("episode_verdict"),
            "recoverable": version.get("recoverable"),
            "layer": layer,
            "split": split,
            "episode_id": episode_id,
            "duplicate_session": duplicate,
            "unrecoverable_edit": version.get("unrecoverable_edit"),
        }
        versions_out.append(row)
        parent_hash = version.get("code_hash")
    meta = {
        "run_id": run_id,
        "step": step,
        "uid": session_id,
        "session_index": session_id,
        "op_id": op_id,
        "family": family_of(op_id),
        "layer": layer,
        "split": split,
        "episode_id": episode_id,
    }
    edits = edits_from_versions(rebuilt["versions"], meta)
    first = first_pass_info(rebuilt["versions"])
    return {
        "session": {
            "run_id": run_id,
            "step": step,
            "session_id": session_id,
            "layer": layer,
            "split": split,
            "op_id": op_id,
            "family": family_of(op_id),
            "episode_id": episode_id,
            "episode_aligned": episode_dir is not None,
            "readable_traj": traj_json.exists() and npz.exists(),
            "decode_ok": decode_ok,
            "decode_error": decode_error,
            "n_versions": len(versions_out),
            "n_writes": rebuilt["writes"],
            "n_verify": rebuilt["verify_count"],
            "unrecoverable": rebuilt["unrecoverable"],
            "duplicate_session": duplicate,
            "saved_final_hash": saved_final,
            "reconstructed_final_hash": rebuilt["final_hash"],
            "final_hash_match": bool(saved_final and rebuilt["final_hash"] and saved_final == rebuilt["final_hash"]),
            "kernel_attempts": kernel_attempts,
            **first,
            "in_27": op_id in USABLE_27,
        },
        "versions": versions_out,
        "edits": edits,
        "decoded_preview": (text or "")[:500],
    }


def summarize_layer(sessions: list[dict], versions: list[dict], edits: list[dict]) -> dict:
    version_hist = Counter()
    by_session = defaultdict(int)
    for row in versions:
        by_session[row["session_index"]] += 1
    for session in sessions:
        n = session["n_versions"]
        if n <= 0:
            version_hist["0"] += 1
        elif n == 1:
            version_hist["1"] += 1
        elif n == 2:
            version_hist["2"] += 1
        elif n == 3:
            version_hist["3"] += 1
        else:
            version_hist[">=4"] += 1
    real_edits = [row for row in edits if not row.get("same_hash")]
    both_compiled = [row for row in real_edits if row.get("both_compiled")]
    kinds = Counter(row["kind"] for row in both_compiled)
    first_pass = [row for row in sessions if row.get("first_pass")]
    first_kind = Counter(row.get("first_pass_kind") for row in first_pass)
    n_sess = max(len(sessions), 1)
    return {
        "n_sessions": len(sessions),
        "n_readable": sum(1 for row in sessions if row.get("readable_traj")),
        "n_decode_ok": sum(1 for row in sessions if row.get("decode_ok")),
        "n_episode_aligned": sum(1 for row in sessions if row.get("episode_aligned")),
        "n_versions": len(versions),
        "version_hist": dict(version_hist),
        "n_edits": len(real_edits),
        "n_same_hash": sum(1 for row in edits if row.get("same_hash")),
        "n_both_compiled_edits": len(both_compiled),
        "edit_kinds_both_compiled": dict(kinds),
        "n_first_pass": len(first_pass),
        "first_pass_kinds": dict(first_kind),
        "mean_edits_per_session": len(real_edits) / n_sess,
        "mean_first_pass_per_session": len(first_pass) / n_sess,
        "n_unrecoverable_sessions": sum(1 for row in sessions if row.get("unrecoverable")),
        "unrecoverable_rate": sum(1 for row in sessions if row.get("unrecoverable")) / n_sess,
        "final_hash_match": sum(1 for row in sessions if row.get("final_hash_match")),
        "n_ops": len({row["op_id"] for row in sessions if row.get("op_id") and row["op_id"] != "unknown"}),
        "n_families": len({row["family"] for row in sessions if row.get("family")}),
        "in_27_sessions": sum(1 for row in sessions if row.get("in_27")),
    }


def step_curve(sessions: list[dict], edits: list[dict], versions: list[dict]) -> list[dict]:
    by_step_s = defaultdict(list)
    by_step_e = defaultdict(list)
    by_step_v = defaultdict(list)
    for row in sessions:
        by_step_s[row["step"]].append(row)
    for row in edits:
        by_step_e[row["step"]].append(row)
    for row in versions:
        by_step_v[row["step"]].append(row)
    curve = []
    for step in sorted(by_step_s):
        sess = by_step_s[step]
        real = [row for row in by_step_e[step] if not row.get("same_hash")]
        compiled = [row for row in real if row.get("both_compiled")]
        repairs = [row for row in compiled if row.get("kind") == "repair"]
        first = [row for row in sess if row.get("first_pass")]
        first_v0 = [row for row in first if row.get("first_pass_kind") == "first_version"]
        decoy = 0
        n_verdict = 0
        for version in by_step_v[step]:
            verdict = version.get("episode_verdict") or {}
            if verdict:
                n_verdict += 1
                if verdict.get("decoy_kernel") is True:
                    decoy += 1
        n = max(len(sess), 1)
        curve.append(
            {
                "step": step,
                "n_sessions": len(sess),
                "mean_edits": len(real) / n,
                "first_pass_rate": len(first) / n,
                "repair_share": (len(repairs) / len(compiled)) if compiled else None,
                "first_version_pass_share": (len(first_v0) / len(first)) if first else None,
                "decoy_share": (decoy / n_verdict) if n_verdict else None,
                "mean_writes": sum(row.get("n_writes") or 0 for row in sess) / n,
                "unrecoverable_share": sum(1 for row in sess if row.get("unrecoverable")) / n,
                "splits": dict(Counter(row.get("split") for row in sess)),
            }
        )
    return curve


def render_q1(payload: dict) -> str:
    lines = [
        "# Q1｜版本台账",
        "",
        "冻结 27B 层与 cudaLLM 层分开写，不合计。cudaLLM 层不进 27 题分母，不决定 Q1b 规模，不进 GO 门槛。",
        "旧提示没有动态 shape 约定，cudaLLM 结果只作跨 shape 迁移诊断的产出率旁证。本轮不算 u*。",
        "",
        f"tokenizer：`{payload['tokenizer_dir']}`",
        f"tokenizer 哈希：`{json.dumps(payload['tokenizer_hashes'], ensure_ascii=False)}`",
        "",
        "## 试跑核对",
        "",
        json.dumps(payload["trial"], indent=2, ensure_ascii=False),
        "",
    ]
    for layer_name, block in payload["layers"].items():
        summary = block["summary"]
        lines.extend(
            [
                f"## {layer_name}",
                "",
                f"- session {summary['n_sessions']}，可读轨迹 {summary['n_readable']}，解码成功 {summary['n_decode_ok']}",
                f"- episode 对齐 {summary['n_episode_aligned']}，版本 {summary['n_versions']}",
                f"- 版本数分布 {summary['version_hist']}",
                f"- 非同哈希修改 {summary['n_edits']}，父子都编译 {summary['n_both_compiled_edits']}，类型 {summary['edit_kinds_both_compiled']}",
                f"- 首次通过 {summary['n_first_pass']}，其中 {summary['first_pass_kinds']}",
                f"- 每会话修改 {summary['mean_edits_per_session']:.3f}，每会话首次通过 {summary['mean_first_pass_per_session']:.3f}",
                f"- 27 题子集 session {summary['in_27_sessions']}，覆盖题 {summary['n_ops']}，族 {summary['n_families']}",
                f"- 重建终稿哈希与保存文件一致 {summary['final_hash_match']}",
                "",
            ]
        )
        if block.get("subset_27"):
            sub = block["subset_27"]
            lines.extend(
                [
                    "### 27 题子集",
                    "",
                    f"- session {sub['n_sessions']}，父子都编译修改 {sub['n_both_compiled_edits']}，覆盖题 {sub['n_ops']}，族 {sub['n_families']}",
                    "",
                ]
            )
        if block.get("curve"):
            lines.extend(["### 逐步曲线", "", "| step | n | 修改/会话 | 首次通过率 | 修复占比 | 首版通过占比 | decoy | Write | 不可恢复 | split |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
            for row in block["curve"]:
                lines.append(
                    f"| {row['step']} | {row['n_sessions']} | {row['mean_edits']:.3f} | {row['first_pass_rate']:.3f} | "
                    f"{row['repair_share']} | {row['first_version_pass_share']} | {row['decoy_share']} | "
                    f"{row['mean_writes']:.2f} | {row['unrecoverable_share']:.3f} | {row['splits']} |"
                )
            lines.append("")
    q1b = payload["q1b_scale"]
    lines.extend(
        [
            "## Q1b 规模（只看 27 题子集）",
            "",
            f"- 父子都能编译的修改 {q1b['both_compiled_edits']}，题 {q1b['ops']}，族 {q1b['families']}",
            f"- 门槛：≥150 条、≥18 题、≥3 族 → {'够用，Q1b 只做第一批' if q1b['enough'] else '不足，Q1b 按两批执行'}",
            "",
            "## 登记但不进主分析的 run",
            "",
        ]
    )
    for item in payload.get("registered_only", []):
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def process_run(
    *,
    tokenizer: TokenizerHolder,
    run_dir: Path,
    run_id: str,
    layer: str,
    code_dir: Path,
    val_ids: set[str],
    steps: set[int] | None = None,
    session_limit: int | None = None,
    sample_seed: int | None = None,
) -> dict:
    episode_root = run_dir / "episodes"
    if not episode_root.exists():
        episode_root = None
    sessions = []
    versions = []
    edits = []
    seen = set()
    collected = list(iter_sessions(run_dir) or [])
    if steps is not None:
        collected = [item for item in collected if item[0] in steps]
    if sample_seed is not None and session_limit is not None:
        rng = random.Random(sample_seed)
        collected = list(collected)
        rng.shuffle(collected)
        collected = collected[:session_limit]
        collected.sort(key=lambda item: (item[0], item[1].name))
    elif session_limit is not None:
        collected = collected[:session_limit]
    for index, (step, session_dir) in enumerate(collected, start=1):
        if index == 1 or index % 200 == 0 or index == len(collected):
            print(f"{run_id} {index}/{len(collected)} step_{step} {session_dir.name}", flush=True)
        result = process_session(
            tokenizer=tokenizer,
            decoded_text=None,
            session_dir=session_dir,
            run_id=run_id,
            step=step,
            layer=layer,
            episode_root=episode_root,
            code_dir=code_dir,
            val_ids=val_ids,
            seen_sessions=seen,
        )
        sessions.append(result["session"])
        versions.extend(result["versions"])
        edits.extend(result["edits"])
    return {"sessions": sessions, "versions": versions, "edits": edits}


def process_frozen(tokenizer: TokenizerHolder, code_dir: Path) -> dict:
    mapping = [
        ("v4_p1_frozen", V4_SRC / "p1/ray_home/input/logs/v4-qwen38-27b-frozen/p1_pilot", V4_SRC / "p1"),
        ("v4_p2_frozen", V4_SRC / "p2/ray_home/input/logs/v4-qwen38-27b-frozen/p2_screen", V4_SRC / "p2"),
    ]
    sessions = []
    versions = []
    edits = []
    seen = set()
    # Build episode index from artifacts and retained episodes.
    episode_dirs = []
    for stage in ("p1", "p2"):
        for folder in ("artifacts", "episodes_retained"):
            root = V4_SRC / stage / folder
            if root.exists():
                episode_dirs.extend([p for p in root.rglob("*") if p.is_dir() and (p / "output").exists()])
    by_name = {p.name: p for p in episode_dirs}
    for path in episode_dirs:
        manifest = path / "export_manifest.json"
        if not manifest.exists():
            continue
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        episode_dir = payload.get("episode_dir")
        if episode_dir:
            by_name[Path(episode_dir).name] = path

    class FrozenTokenizer(TokenizerHolder):
        pass

    for run_id, log_root, stage_root in mapping:
        if not log_root.exists():
            continue
        fake_run = log_root.parent.parent  # unused
        for step_dir in sorted(log_root.glob("step_*")):
            step = int(step_dir.name.split("_")[1])
            for session_dir in sorted(p for p in step_dir.iterdir() if p.is_dir()):
                text = None
                npz = session_dir / "trajectory.npz"
                if npz.exists():
                    text = tokenizer.decode_npz(npz)
                result = process_session(
                    tokenizer=None,
                    decoded_text=text or "",
                    session_dir=session_dir,
                    run_id=run_id,
                    step=step,
                    layer="frozen_27b",
                    episode_root=stage_root,
                    code_dir=code_dir,
                    val_ids=set(),
                    seen_sessions=seen,
                    episode_index=by_name,
                )
                sessions.append(result["session"])
                versions.extend(result["versions"])
                edits.extend(result["edits"])
    return {"sessions": sessions, "versions": versions, "edits": edits}


def trial_check(trial: dict, *, episode_root: Path, versions: list[dict]) -> dict:
    sessions = trial["sessions"]
    n = len(sessions)
    aligned = sum(1 for row in sessions if row.get("episode_aligned"))
    hash_match = sum(1 for row in sessions if row.get("final_hash_match"))
    hash_compared = sum(1 for row in sessions if row.get("saved_final_hash") and row.get("reconstructed_final_hash"))
    attempt_compared = 0
    attempt_match = 0
    samples = []
    versions_by_session = defaultdict(list)
    for row in versions:
        versions_by_session[row["session_index"]].append(row)
    for row in sessions:
        episode_id = row.get("episode_id")
        episode_dir = episode_root / episode_id if episode_id else None
        kernel_hashes = []
        if episode_dir is not None and (episode_dir / "final-eval").exists():
            for path in sorted((episode_dir / "final-eval").glob("kernel-attempt-*.py")):
                kernel_hashes.append({"name": path.name, "sha256": sha256_file(path)})
        recon_hashes = [item.get("code_hash") for item in versions_by_session.get(row["session_id"], [])]
        matched_attempts = []
        for item in kernel_hashes:
            attempt_compared += 1
            hit = item["sha256"] in recon_hashes
            attempt_match += int(hit)
            matched_attempts.append({**item, "in_reconstructed_versions": hit})
        samples.append(
            {
                "session_id": row["session_id"],
                "episode_id": episode_id,
                "op_id": row.get("op_id"),
                "n_versions": row["n_versions"],
                "n_verify": row.get("n_verify"),
                "final_hash_match": row["final_hash_match"],
                "saved_final_hash": row.get("saved_final_hash"),
                "reconstructed_final_hash": row.get("reconstructed_final_hash"),
                "kernel_attempts": matched_attempts or row.get("kernel_attempts"),
                "first_pass": row["first_pass"],
                "unrecoverable": row.get("unrecoverable"),
            }
        )
    return {
        "n_sampled": n,
        "episode_aligned": aligned,
        "final_hash_compared": hash_compared,
        "final_hash_match": hash_match,
        "kernel_attempt_compared": attempt_compared,
        "kernel_attempt_match": attempt_match,
        "samples": samples,
        "note": "试跑后核对重建终稿哈希与 episode output/kernel_code.py，以及 kernel-attempt 文件哈希是否出现在重建版本中。",
    }


def run(out_dir: Path, *, full: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    code_dir = CODE_STORE
    code_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = TokenizerHolder(TOKENIZER_DIR)
    val_ids = load_val_ids()

    formal = PROD_ROOT / "qwen38-27b-cudallm-formal-h2"
    trial_raw = process_run(
        tokenizer=tokenizer,
        run_dir=formal,
        run_id="qwen38-27b-cudallm-formal-h2",
        layer="cudallm",
        code_dir=code_dir,
        val_ids=val_ids,
        steps={1},
        session_limit=20,
        sample_seed=20261224,
    )
    trial = trial_check(trial_raw, episode_root=formal / "episodes", versions=trial_raw["versions"])
    write_json(out_dir / "trial_step1_sample20.json", {"trial": trial, "sessions": trial_raw["sessions"]})

    layers = {}
    all_versions = []
    all_edits = []
    registered = []

    frozen = process_frozen(tokenizer, code_dir)
    frozen_27 = {
        "sessions": [row for row in frozen["sessions"] if row.get("in_27")],
        "versions": [row for row in frozen["versions"] if row.get("op_id") in USABLE_27],
        "edits": [row for row in frozen["edits"] if row.get("op_id") in USABLE_27],
    }
    frozen_other = {
        "sessions": [row for row in frozen["sessions"] if not row.get("in_27")],
        "versions": [row for row in frozen["versions"] if row.get("op_id") not in USABLE_27],
        "edits": [row for row in frozen["edits"] if row.get("op_id") not in USABLE_27],
    }
    layers["frozen_27b / 27题子集"] = {
        "summary": summarize_layer(frozen_27["sessions"], frozen_27["versions"], frozen_27["edits"]),
        "subset_27": summarize_layer(frozen_27["sessions"], frozen_27["versions"], frozen_27["edits"]),
    }
    layers["frozen_27b / 其他"] = {
        "summary": summarize_layer(frozen_other["sessions"], frozen_other["versions"], frozen_other["edits"]),
    }
    all_versions.extend(frozen["versions"])
    all_edits.extend(frozen["edits"])

    if full:
        formal_full = process_run(
            tokenizer=tokenizer,
            run_dir=formal,
            run_id="qwen38-27b-cudallm-formal-h2",
            layer="cudallm",
            code_dir=code_dir,
            val_ids=val_ids,
        )
        # Train-step trend excludes val sessions; steps 10/20 listed separately if mixed.
        train_sessions = [row for row in formal_full["sessions"] if row.get("split") != "val"]
        val_sessions = [row for row in formal_full["sessions"] if row.get("split") == "val"]
        train_ids = {row["session_id"] for row in train_sessions}
        train_versions = [row for row in formal_full["versions"] if row["session_index"] in train_ids]
        train_edits = [row for row in formal_full["edits"] if row["session_index"] in train_ids]
        layers["cudaLLM / formal-h2 训练"] = {
            "summary": summarize_layer(train_sessions, train_versions, train_edits),
            "curve": step_curve(train_sessions, train_edits, train_versions),
            "subset_27": summarize_layer([], [], []),
        }
        layers["cudaLLM / formal-h2 验证"] = {
            "summary": summarize_layer(
                val_sessions,
                [row for row in formal_full["versions"] if row["session_index"] not in train_ids],
                [row for row in formal_full["edits"] if row["session_index"] not in train_ids],
            )
        }
        all_versions.extend(formal_full["versions"])
        all_edits.extend(formal_full["edits"])

        for run_id, label in (
            ("qwen38-27b-cudallm-klfix-h2", "cudaLLM / klfix-h2"),
            ("qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800", "cudaLLM / knee05"),
        ):
            run_dir = PROD_ROOT / run_id
            if not run_dir.exists():
                registered.append(f"{run_id}: missing")
                continue
            block = process_run(
                tokenizer=tokenizer,
                run_dir=run_dir,
                run_id=run_id,
                layer="cudallm",
                code_dir=code_dir,
                val_ids=val_ids,
            )
            layers[label] = {
                "summary": summarize_layer(block["sessions"], block["versions"], block["edits"]),
                "curve": step_curve(block["sessions"], block["edits"], block["versions"]),
            }
            all_versions.extend(block["versions"])
            all_edits.extend(block["edits"])

        for path in sorted(PROD_ROOT.glob("qwen38-27b-cudallm-sow-onpolicy-*")):
            registered.append(f"{path.name}: sow-onpolicy 只登记，不进主分析")
        registered.append("更早的 cudaLLM run 与 segment-grpo-* 只登记")
        registered.append("4B smoke 不进任何分母")

    write_jsonl(out_dir / "versions.jsonl", all_versions)
    write_jsonl(out_dir / "edits.jsonl", all_edits)

    sub = layers["frozen_27b / 27题子集"]["summary"]
    q1b_scale = {
        "both_compiled_edits": sub["n_both_compiled_edits"],
        "ops": sub["n_ops"],
        "families": sub["n_families"],
        "enough": sub["n_both_compiled_edits"] >= 150 and sub["n_ops"] >= 18 and sub["n_families"] >= 3,
    }
    payload = {
        "created_utc": utc_now(),
        "tokenizer_dir": str(TOKENIZER_DIR),
        "tokenizer_hashes": tokenizer.hashes,
        "trial": trial,
        "layers": layers,
        "q1b_scale": q1b_scale,
        "registered_only": registered,
        "npu_used": False,
        "candidate_code_executed": False,
        "weights_loaded": False,
    }
    write_json(out_dir / "summary.json", payload)
    report = render_q1(payload)
    report_path = EDIT / "reports" / "Q1.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EDIT / "q1")
    parser.add_argument("--trial-only", action="store_true")
    args = parser.parse_args()
    payload = run(args.out, full=not args.trial_only)
    print(json.dumps({"q1b_scale": payload["q1b_scale"], "trial": payload["trial"], "layers": {k: v["summary"] for k, v in payload["layers"].items()}}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
