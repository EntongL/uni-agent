"""Build 27 dynamic contracts and Q1b dry-run artifacts. No NPU, no candidate run."""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import secrets
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.edit_credit.io_util import sha256_file, sha256_text, utc_now, write_json, write_jsonl
from experiments.edit_credit.reconstruct_versions import USABLE_27, family_of
from experiments.verification_budget.legal_domain import ELEMENT_CAP, numel
from experiments.verification_budget.s_prospective import (
    BENCH,
    build_prospective_inputs,
    check_reference_cpu,
    read_jsonl,
)

EDIT = Path(__file__).resolve().parent
S_CONTRACTS = REPO / "experiments/verification_budget/s_prospective/contracts.jsonl"
P2_TASK = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec/p2/task_config.yaml")
P2_PARQUET = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec/p2/data/screen.parquet")
P1_PARQUET = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec/p1/data/pilot.parquet")
SCHEMA = "v5.q1b.contract.1"
CONTROL_SEED = 20261223
# The generator is public, so the hidden sizes hang on a secret kept off the repo.
PRIVATE_SEED_NAME = "q1b_private_seed.txt"
V4_RUNS = Path("/mnt/model/lientong/v4_runs")
REPO_ROOT = REPO
GET_INPUTS_RE = re.compile(r"^def get_inputs\(\):.*?(?=^def |\Z)", re.M | re.S)
MODEL_RE = re.compile(r"^class Model\(.*?\n(?=^class |^def |\Z)", re.M | re.S)
INIT_RE = re.compile(r"^def get_init_inputs\(\):.*?(?=^def |\Z)", re.M | re.S)
IMPORT_RE = re.compile(r"^(?:import |from ).*$", re.M)


def extract_model(source: str) -> str:
    match = MODEL_RE.search(source)
    if not match:
        raise RuntimeError("reference source has no class Model")
    return match.group(0)


def tensor_literal(tensor: dict) -> str:
    shape = list(tensor["shape"])
    if tensor.get("dtype") == "int64":
        high = int((tensor.get("value_range") or [0, 2])[1])
        return f"torch.randint(0, {max(high, 1)}, {shape}, dtype=torch.int64)"
    if shape == []:
        return f"torch.tensor({float(tensor.get('value', 3.14))})"
    return f"torch.rand({', '.join(str(x) for x in shape)}, dtype=torch.float32)"


def render_get_inputs(example: dict) -> str:
    lines = ["def get_inputs():", f"    torch.manual_seed({int(example['seed'])})"]
    names = []
    for tensor in example["tensors"]:
        name = tensor["name"]
        names.append(name)
        lines.append(f"    {name} = {tensor_literal(tensor)}")
    lines.append(f"    return [{', '.join(names)}]")
    return "\n".join(lines) + "\n"


def rewrite_operator_src(source: str, example: dict) -> str:
    if "def get_inputs()" not in source:
        raise RuntimeError("operator_src has no get_inputs()")
    imports = "\n".join(IMPORT_RE.findall(source)) or "import torch\nimport torch.nn as nn"
    init_match = INIT_RE.search(source)
    init_src = init_match.group(0).rstrip() + "\n" if init_match else "def get_init_inputs():\n    return []\n"
    rewritten = imports + "\n\n" + extract_model(source).rstrip() + "\n\n" + render_get_inputs(example) + "\n" + init_src
    if extract_model(source) != extract_model(rewritten):
        raise RuntimeError("Model class changed while rewriting get_inputs()")
    return rewritten


def domain_prompt(op_id: str, domain: dict, example: dict) -> str:
    tensors = ", ".join(
        f"{item['name']}{item['shape']}:{item['dtype']}" for item in example["tensors"]
    )
    return (
        "Generate a new Ascend Triton candidate for this episode. Each rollout must\n"
        "write its own ModelNew. Do not paste a finished kernel from memory.\n\n"
        "Read INSTRUCTIONS_PATH once, then REFERENCE_PATH. Write OUTPUT_DIR/kernel_code.py.\n"
        "Pure PyTorch such as `return A * s` is a decoy and scores 0. You must use a\n"
        "real `@triton.jit` kernel with `tl.load` / `tl.store`.\n\n"
        "Required shape only (fill the compute yourself; do not copy a finished body):\n"
        "import torch, torch.nn as nn, triton, triton.language as tl\n"
        "@triton.jit\n"
        "def kernel(in_ptr, out_ptr, scalar, n_elements, BLOCK_SIZE: tl.constexpr):\n"
        "    pid = tl.program_id(0)\n"
        "    nprog = tl.num_programs(0)\n"
        "    # loop tiles with load/store; implement A * s here\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, A, s):\n"
        "        source = A.contiguous()\n"
        "        output = torch.empty_like(source)\n"
        "        grid = (256,)\n"
        "        kernel[grid](source, output, s, source.numel(), BLOCK_SIZE=4096)\n"
        "        return output\n\n"
        "Do not import triton.module. Do not define __call__. No min() around the grid.\n"
        "After writing, run the KernelGYM command in INSTRUCTIONS.md and repair from the\n"
        "short JSON summary if decoy_kernel is true. Do not read .claude/skills.\n\n"
        f"Legal domain for {op_id}: dtype {domain.get('dtype')}, layout {domain.get('layout')}, "
        f"shape_mutable={domain.get('shape_mutable')}, element_cap={domain.get('element_cap')}. "
        "The implementation must be correct for every legal shape in this domain, "
        "not only the public example.\n"
        f"Public example s0: {tensors}. init_args={example.get('init_args')}.\n"
    )


def hidden_shape_tokens(point: dict) -> list[str]:
    tokens = []
    shape = point["shape"]
    if shape and shape != [[]]:
        tokens.append(json.dumps(shape, separators=(",", ":")))
    for tensor in point["tensors"]:
        tshape = tensor["shape"]
        if not tshape:
            continue
        tokens.append(json.dumps(tshape, separators=(",", ":")))
        tokens.append("torch.rand(" + ", ".join(str(x) for x in tshape))
        tokens.append("torch.randint(0, ")
    return [token for token in tokens if token and token not in {"[]", "torch.randint(0, "}]


def public_tokens(public_example: dict) -> set[str]:
    tokens = {json.dumps(public_example["shape"], separators=(",", ":"))}
    for tensor in public_example.get("tensors") or []:
        if tensor.get("shape"):
            tokens.add(json.dumps(tensor["shape"], separators=(",", ":")))
            tokens.add("torch.rand(" + ", ".join(str(x) for x in tensor["shape"]))
    return tokens


def leak_hits(text: str, hidden_points: list[dict], public_shape, public_example: dict | None = None) -> list[str]:
    hits = []
    visible = public_tokens(public_example or {"shape": public_shape, "tensors": []})
    visible.add(json.dumps(public_shape, separators=(",", ":")))
    for point in hidden_points:
        if point["shape"] == public_shape:
            continue
        for token in hidden_shape_tokens(point):
            if token in visible:
                continue
            if token in text:
                hits.append(f"{point['input_id']}:{token}")
    return hits


def load_source_rows() -> dict[str, dict]:
    import pyarrow.parquet as pq

    rows = {}
    for path in (P1_PARQUET, P2_PARQUET):
        if not path.exists():
            continue
        for row in pq.read_table(path).to_pylist():
            extra = row.get("extra_info") or {}
            op_id = extra.get("instance_id")
            if op_id and not str(op_id).endswith(".py"):
                op_id = str(op_id) + ".py"
            if op_id:
                rows[op_id] = row
    return rows


def cpu_check_point(op_id: str, point: dict) -> dict:
    example = {
        "seed": point["seed"],
        "tensors": point["tensors"],
        "init_args": point.get("init_args") or [],
    }
    result = check_reference_cpu(op_id, example)
    expected = point.get("expected_output") or {}
    shape_ok = True
    dtype_ok = True
    if expected.get("shape") is not None and result.get("output_shape") is not None:
        shape_ok = list(result["output_shape"]) == list(expected["shape"])
    if expected.get("dtype") and result.get("output_dtype"):
        dtype_ok = expected["dtype"] in str(result["output_dtype"])
    result["shape_ok"] = shape_ok
    result["dtype_ok"] = dtype_ok
    result["ok"] = bool(result.get("ok") and shape_ok and dtype_ok)
    result["input_id"] = point["input_id"]
    return result


def stratified_control(ops: list[str], seed: int = CONTROL_SEED, n: int = 15) -> list[str]:
    rng = random.Random(seed)
    by_family: dict[str, list[str]] = {}
    for op_id in sorted(ops):
        by_family.setdefault(family_of(op_id), []).append(op_id)
    chosen = []
    families = sorted(by_family)
    while len(chosen) < n and any(by_family[family] for family in families):
        for family in families:
            if len(chosen) >= n:
                break
            pool = by_family[family]
            if not pool:
                continue
            pick = pool.pop(rng.randrange(len(pool)))
            chosen.append(pick)
    return chosen


def utc_stamp() -> str:
    from experiments.edit_credit.io_util import utc_stamp as _stamp

    return _stamp()


def make_sealed_dir(stamp: str | None = None) -> Path:
    stamp = stamp or utc_stamp()
    path = V4_RUNS / f"q1b_sealed_{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    os.chmod(path, 0o700)
    return path


def hidden_payload_hash(payload: dict) -> str:
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def load_private_seed(directory: Path | None = None) -> str:
    path = (directory or V4_RUNS) / PRIVATE_SEED_NAME
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(16), encoding="utf-8")
        os.chmod(path, 0o600)
    return path.read_text(encoding="utf-8").strip()


def redraw_hidden(op_id: str, inputs: list[dict], private_seed: str) -> list[dict]:
    """Move every hidden point to a privately drawn size; medium-0 stays public.

    Only axes that already vary inside a stratum move, so constructor-fixed axes
    (GEMM K and N, normalization features) cannot. Axes that share a base size,
    such as the K of a matmul pair, get the same shift and stay linked. The tail
    and pre-alignment offsets around the new base are kept.
    """
    rng = random.Random(f"{private_seed}:{op_id}")
    public = {json.dumps(row["shape"]) for row in inputs}
    redrawn = []
    for stratum in ("small", "medium", "large"):
        rows = [row for row in inputs if row["stratum"] == stratum]
        for _attempt in range(1000):
            moved = _shift_stratum(rows, rng)
            if not any(json.dumps(row["shape"]) in public for row in moved if row["input_id"] != "medium-0"):
                break
        else:
            raise RuntimeError(f"{op_id} {stratum}: no private size avoids the public table")
        redrawn.extend(moved)
    return redrawn


def _shift_stratum(rows: list[dict], rng: random.Random) -> list[dict]:
    base = next(row for row in rows if row["input_id"].endswith("-0"))
    base_shapes = [tensor["shape"] for tensor in base["tensors"]]
    varying = {
        (t, axis)
        for row in rows
        for t, tensor in enumerate(row["tensors"])
        for axis, size in enumerate(tensor["shape"])
        if size != base_shapes[t][axis]
    }
    # Upward only: a shrunken batch or side could drop below a legal minimum.
    sizes = sorted({base_shapes[t][axis] for t, axis in varying})
    shift = {size: rng.randint(1, max(12, size // 3)) for size in sizes}
    moved = []
    for row in rows:
        row = json.loads(json.dumps(row))
        if row["input_id"] != "medium-0":
            for t, tensor in enumerate(row["tensors"]):
                tensor["shape"] = [
                    size + (shift[base_shapes[t][axis]] if (t, axis) in varying else 0)
                    for axis, size in enumerate(tensor["shape"])
                ]
                if tensor["dtype"] == "int64":
                    # Class labels must stay below the redrawn class count.
                    tensor["value_range"] = [0, row["tensors"][0]["shape"][1]]
            row["shape"] = [list(tensor["shape"]) for tensor in row["tensors"] if tensor["shape"]]
            row["constraints"] = {"variant": row["constraints"].get("variant")}
            # Filled from the reference run, which is the authority on output shape.
            row["expected_output"] = {}
            row["seed"] = rng.randrange(2**31 - 1)
        moved.append(row)
    return moved


def all_public_tokens(hidden_by_op: dict[str, dict]) -> set[str]:
    tokens: set[str] = set()
    for payload in hidden_by_op.values():
        tokens |= public_tokens(payload["public_example"])
        tokens.add(json.dumps(payload["public_example"]["shape"], separators=(",", ":")))
    return tokens


def leak_hits_excluding_public(text: str, hidden_points: list[dict], public_shape, public_example: dict, extra_visible: set[str]) -> list[str]:
    hits = []
    visible = public_tokens(public_example or {"shape": public_shape, "tensors": []})
    visible.add(json.dumps(public_shape, separators=(",", ":")))
    visible |= extra_visible
    for point in hidden_points:
        if point["shape"] == public_shape:
            continue
        for token in hidden_shape_tokens(point):
            if token in visible:
                continue
            if token in text:
                hits.append(f"{point['input_id']}:{token}")
    return hits


def scan_paths_for_leaks(paths: list[Path], hidden_by_op: dict[str, dict]) -> list[str]:
    hits = []
    extra_visible = all_public_tokens(hidden_by_op)
    for path in paths:
        if not path.exists():
            continue
        files = [path] if path.is_file() else [item for item in path.rglob("*") if item.is_file()]
        for file_path in files:
            if file_path.suffix.lower() in {".png", ".jpg", ".pyc", ".so", ".npz", ".parquet"}:
                continue
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            # Agent-visible files are checked against their own operator only.
            matched_op = None
            for op_id in hidden_by_op:
                token = op_id.replace("/", "_")
                if token in str(file_path):
                    matched_op = op_id
                    break
            ops = [matched_op] if matched_op else list(hidden_by_op)
            for op_id in ops:
                payload = hidden_by_op[op_id]
                public = payload["public_example"]["shape"]
                hidden = [row for row in payload["inputs"] if row["input_id"] != "medium-0"]
                found = leak_hits_excluding_public(
                    text, hidden, public, payload["public_example"], extra_visible
                )
                if found:
                    hits.append(f"{file_path}:{op_id}:{found[0].split(':', 1)[0]}")
                    if len(hits) >= 50:
                        return hits
    return hits


def prepare(out_dir: Path, *, sealed_dir: Path | None = None) -> dict:
    private_seed = load_private_seed()
    hidden_seed = "sha256:" + sha256_text(private_seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    diffs = out_dir / "contract_diffs"
    visible = out_dir / "agent_visible"
    diffs.mkdir(exist_ok=True)
    visible.mkdir(exist_ok=True)
    if sealed_dir is None:
        sealed_dir = make_sealed_dir()
    else:
        sealed_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(sealed_dir, 0o700)
    if REPO_ROOT in sealed_dir.resolve().parents or sealed_dir.resolve() == REPO_ROOT:
        raise RuntimeError(f"sealed dir must stay outside the repo: {sealed_dir}")

    existing_contracts = {row["op_id"]: row for row in read_jsonl(out_dir / "contracts.jsonl")}
    s_rows = read_jsonl(S_CONTRACTS)
    s_index = {row["op_id"]: index for index, row in enumerate(s_rows)}
    remaining = sorted(op_id for op_id in USABLE_27 if op_id not in s_index)
    source_rows = load_source_rows()
    contracts = []
    parquet_rows = []
    cpu_rows = []
    public_cpu_rows = []
    visible_hashes = {}
    hidden_manifest = {}
    hidden_by_op = {}
    blockers = []

    ordered = [row["op_id"] for row in s_rows] + remaining
    if set(ordered) != USABLE_27:
        blockers.append("usable_27_mismatch")

    for op_id in ordered:
        if op_id in s_index:
            op_index = s_index[op_id]
            reused = True
        else:
            op_index = 8 + remaining.index(op_id)
            reused = False
        built = build_prospective_inputs(op_id, op_index)
        frozen_public = None
        if op_id in existing_contracts:
            frozen_public = existing_contracts[op_id]["public_example"]
        elif reused:
            frozen_public = next(row for row in s_rows if row["op_id"] == op_id)["public_example"]
        if frozen_public is not None:
            if frozen_public["shape"] != built["public_example"]["shape"]:
                blockers.append(f"s0_shape_changed:{op_id}")
            built["public_example"] = {
                **built["public_example"],
                "shape": frozen_public["shape"],
                "tensors": frozen_public["tensors"],
                "seed": frozen_public["seed"],
                "init_args": frozen_public.get("init_args") or built["public_example"].get("init_args"),
            }
            for row in built["inputs"]:
                if row["input_id"] == "medium-0":
                    row["shape"] = frozen_public["shape"]
                    row["tensors"] = frozen_public["tensors"]
                    row["seed"] = frozen_public["seed"]
        table = {json.dumps(row["shape"]) for row in built["inputs"]}
        built["inputs"] = redraw_hidden(op_id, built["inputs"], private_seed)
        kept = [row["input_id"] for row in built["inputs"] if row["input_id"] != "medium-0" and json.dumps(row["shape"]) in table]
        if kept:
            blockers.append(f"hidden_shape_still_public:{op_id}:{len(kept)}")
        if any(numel(shape) > ELEMENT_CAP for row in built["inputs"] for shape in row["shape"]):
            blockers.append(f"over_element_cap:{op_id}")
        source = (BENCH / op_id).read_text(encoding="utf-8")
        rewritten = rewrite_operator_src(source, built["public_example"])
        diff_path = diffs / f"{op_id.replace('/', '_')}.diff"
        diff_path.write_text(
            "--- original\n+++ public_example_get_inputs\n"
            + f"model_unchanged: {extract_model(source) == extract_model(rewritten)}\n"
            + f"original_sha256: {sha256_text(source)}\n"
            + f"rewritten_sha256: {sha256_text(rewritten)}\n",
            encoding="utf-8",
        )
        prompt = domain_prompt(op_id, built["domain"], built["public_example"])
        hidden = [row for row in built["inputs"] if row["input_id"] != "medium-0"]
        agent_dir = visible / op_id.replace("/", "_")
        agent_dir.mkdir(exist_ok=True)
        (agent_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        (agent_dir / "reference.py").write_text(rewritten, encoding="utf-8")
        leaks = leak_hits(
            prompt + "\n" + rewritten,
            hidden,
            built["public_example"]["shape"],
            built["public_example"],
        )
        if leaks:
            blockers.append(f"shape_leak:{op_id}")
        point_checks = [cpu_check_point(op_id, point) for point in built["inputs"]]
        for point, checked in zip(built["inputs"], point_checks, strict=True):
            if not point["expected_output"] and checked.get("output_shape") is not None:
                dtype = str(checked["output_dtype"]).replace("torch.", "")
                point["expected_output"] = {"shape": checked["output_shape"], "dtype": dtype}
        cpu_rows.extend({"op_id": op_id, **row} for row in point_checks)
        public_cpu_rows.extend(
            {"op_id": op_id, "input_id": row["input_id"], "ok": row.get("ok"), "device": "cpu"}
            for row in point_checks
            if row.get("input_id") == "medium-0"
        )
        if any(not row.get("ok") for row in point_checks):
            blockers.append(f"reference_cpu_failed:{op_id}")
        sealed_payload = {
            "op_id": op_id,
            "hidden_seed": hidden_seed,
            "inputs": built["inputs"],
            "public_example": built["public_example"],
            "voided_previous_hidden_points": True,
        }
        write_json(sealed_dir / f"{op_id.replace('/', '_')}.json", sealed_payload)
        hidden_by_op[op_id] = sealed_payload
        hidden_manifest[op_id] = {
            "hidden_count": len(hidden),
            "sha256": hidden_payload_hash({"op_id": op_id, "hidden": hidden}),
        }
        contract = {
            "schema_version": SCHEMA,
            "op_id": op_id,
            "family": family_of(op_id),
            "reused_s_contract": reused,
            "s_op_index": op_index if reused else None,
            "shape_domain": built["domain"],
            "public_example": {
                "input_id": built["public_example"]["input_id"],
                "shape": built["public_example"]["shape"],
                "tensors": built["public_example"]["tensors"],
                "seed": built["public_example"]["seed"],
                "init_args": built["public_example"]["init_args"],
            },
            "n_points": 12,
            "hidden_count": 11,
            "hidden_seed": hidden_seed,
            "hidden_sha256": hidden_manifest[op_id]["sha256"],
            "overlap_with_v4_development_shapes": built["overlap_with_v4_development_shapes"],
            "reference_sha256": sha256_text(source),
            "rewritten_reference_sha256": sha256_text(rewritten),
            "prompt_sha256": sha256_text(prompt),
            "model_class_unchanged": True,
            "model_visible": {
                "legal_domain": True,
                "one_public_example": True,
                "hidden_points": False,
            },
        }
        contracts.append(contract)
        visible_hashes[op_id] = {
            "prompt_sha256": contract["prompt_sha256"],
            "rewritten_reference_sha256": contract["rewritten_reference_sha256"],
        }
        parquet_rows.append(dynamic_parquet_row(op_id, rewritten, prompt, source_rows, len(parquet_rows)))

    write_jsonl(out_dir / "contracts.jsonl", contracts)
    write_json(out_dir / "visible_hashes.json", visible_hashes)
    write_jsonl(sealed_dir / "cpu_reference_checks.jsonl", cpu_rows)
    write_jsonl(out_dir / "cpu_reference_public.jsonl", public_cpu_rows)
    write_json(
        out_dir / "hidden_manifest.json",
        {
            "hidden_seed": hidden_seed,
            "sealed_dir": str(sealed_dir),
            "n_ops": len(hidden_manifest),
            "ops": hidden_manifest,
            "previous_hidden_points_voided": True,
            "shapes_depend_on_seed": True,
            "note": "Hidden sizes are shifted by a private seed stored outside the repo. Only its hash is recorded.",
        },
    )
    control = stratified_control(sorted(USABLE_27))
    write_json(
        out_dir / "original_prompt_sample.json",
        {"seed": CONTROL_SEED, "n": 15, "ops": control, "frozen_before_generation": True},
    )

    leak_scan_roots = [
        out_dir / "agent_visible",
        out_dir / "contracts.jsonl",
        out_dir / "visible_hashes.json",
        out_dir / "cpu_reference_public.jsonl",
        out_dir / "hidden_manifest.json",
        REPO_ROOT / "experiments/edit_credit",
    ]
    worktree_hits = scan_paths_for_leaks(leak_scan_roots, hidden_by_op)
    if worktree_hits:
        blockers.append(f"worktree_shape_leak:{len(worktree_hits)}")

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist(parquet_rows), out_dir / "q1b_dynamic.parquet")
    except Exception as exc:  # noqa: BLE001
        blockers.append(f"parquet_write_failed:{exc}")

    payload = {
        "created_utc": utc_now(),
        "n_contracts": len(contracts),
        "n_reused_s": sum(1 for row in contracts if row["reused_s_contract"]),
        "n_generated": sum(1 for row in contracts if not row["reused_s_contract"]),
        "cpu_ok": all(row.get("ok") for row in cpu_rows),
        "hidden_seed": hidden_seed,
        "sealed_dir": str(sealed_dir),
        "worktree_leak_hits": worktree_hits[:10],
        "shape_table_independent_of_seed": False,
        "blockers": blockers,
        "npu_used": False,
        "candidate_code_executed": False,
        "depends_on_uncommitted_patches": True,
    }
    write_json(out_dir / "prepare_summary.json", payload)
    write_json(sealed_dir / "prepare_summary.json", payload)
    return payload


def dynamic_parquet_row(op_id: str, rewritten: str, prompt: str, source_rows: dict, index: int) -> dict:
    base = source_rows.get(op_id) or source_rows.get(op_id[:-3] if op_id.endswith(".py") else op_id)
    extra = {
        "index": index,
        "instance_id": op_id[:-3] if op_id.endswith(".py") else op_id,
        "split": "q1b",
        "tools_kwargs": {
            "task": {
                "name": "triton_op_generator",
                "metadata": {
                    "instance_id": op_id[:-3] if op_id.endswith(".py") else op_id,
                    "operator_src": rewritten,
                    "operator_relpath": op_id,
                    "op_name": Path(op_id).stem,
                },
            }
        },
    }
    if base:
        extra = dict(base.get("extra_info") or extra)
        extra["tools_kwargs"] = dict(extra.get("tools_kwargs") or {})
        task = dict((extra["tools_kwargs"].get("task") or {}))
        metadata = dict(task.get("metadata") or {})
        metadata["operator_src"] = rewritten
        task["metadata"] = metadata
        extra["tools_kwargs"]["task"] = task
        extra["split"] = "q1b_dynamic"
        extra["index"] = index
    return {
        "data_source": "ascend_triton",
        "ability": "kernel",
        "prompt": [{"role": "user", "content": prompt}],
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": extra,
    }


def original_parquet_row(op_id: str, source_rows: dict, index: int) -> dict:
    base = source_rows.get(op_id) or source_rows.get(op_id[:-3] if op_id.endswith(".py") else op_id)
    if not base:
        raise RuntimeError(f"missing original parquet row for {op_id}")
    extra = dict(base.get("extra_info") or {})
    extra["split"] = "q1b_original"
    extra["index"] = index
    return {
        "data_source": base.get("data_source") or "ascend_triton",
        "ability": base.get("ability") or "kernel",
        "prompt": base.get("prompt"),
        "reward_model": base.get("reward_model") or {"style": "rule", "ground_truth": ""},
        "extra_info": extra,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EDIT / "q1b")
    parser.add_argument("--sealed-dir", type=Path)
    args = parser.parse_args()
    payload = prepare(args.out, sealed_dir=args.sealed_dir)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if payload["blockers"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
