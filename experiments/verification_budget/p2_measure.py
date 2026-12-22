"""Paired NPU timing for candidates that already passed the reuse audit.

One process measures one operator and one session. The parent retries a dead
process once. It does not launch a model and it does not write the source run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.verification_budget.p2_followup import (  # noqa: E402
    SCHEMA_VERSION,
    _copy_matching_state,
    _init_args,
    _load_module,
    _read_csv,
    _release_cache,
    _tensor_from_spec,
    read_jsonl,
)
from experiments.verification_budget.p2_score import COMMON_INPUTS  # noqa: E402

WARMUP = 5
REPS = 5
BLOCKS = 8
AA_BLOCKS = 40
RTOL = 2 ** -13
ATOL = 1e-5


def _sync():
    import torch

    torch.npu.synchronize()


def _call_ns(fn) -> int:
    _sync()
    started = time.perf_counter_ns()
    fn()
    _sync()
    return time.perf_counter_ns() - started


def _median(values: list[int]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _close(left, right) -> tuple[bool, float]:
    import torch

    if left.shape != right.shape or left.dtype != right.dtype:
        return False, float("inf")
    if left.dtype.is_floating_point:
        if not bool(torch.isfinite(left).all().item() and torch.isfinite(right).all().item()):
            return False, float("inf")
        error = float((left - right).abs().max().item()) if left.numel() else 0.0
        return bool(torch.allclose(left, right, rtol=RTOL, atol=ATOL)), error
    same = bool(torch.equal(left, right))
    return same, 0.0 if same else float("inf")


def _build_tensors(point, device):
    import torch

    values = []
    for index, spec in enumerate(point["tensors"]):
        value = _tensor_from_spec(spec, int(point["seed"]) + index + 1)
        if hasattr(value, "to"):
            value = value.to(device)
        values.append(value)
    return values


def _construct(module, class_name: str, init_args: list, device: str, train: bool):
    import torch

    ctor = getattr(module, class_name)
    try:
        model = ctor(*_init_args(init_args))
    except TypeError:
        model = ctor()
    model = model.to(device)
    if train:
        model.train()
    else:
        model.eval()
    return model


def _restore(model, snapshot):
    if snapshot is not None:
        model.load_state_dict(snapshot)


def _forward_status(reference, candidate, tensors, snapshot, seed: int) -> tuple[str, float, str]:
    import torch

    torch.manual_seed(seed)
    if hasattr(torch, "npu") and hasattr(torch.npu, "manual_seed"):
        torch.npu.manual_seed(seed)
    _restore(reference, snapshot)
    if candidate is not None:
        _restore(candidate, None)
    try:
        ref_out = reference(*tensors)
        _sync()
    except Exception as exc:  # noqa: BLE001
        return "reference_failed", float("inf"), f"{type(exc).__name__}: {exc}"
    if candidate is None:
        return "pass", 0.0, ""
    try:
        cand_out = candidate(*tensors)
        _sync()
    except Exception as exc:  # noqa: BLE001
        text = f"{type(exc).__name__}: {exc}"
        if "compile" in text.lower() or "MLIR" in text or "triton" in text.lower():
            return "compile_fail", float("inf"), text
        return "wrong", float("inf"), text
    ok, error = _close(cand_out, ref_out)
    return ("pass" if ok else "wrong"), error, ""


def _block(calls: list[tuple[str, object]], rng: random.Random, restore) -> dict:
    order = [name for name, _fn in calls for _ in range(REPS)]
    rng.shuffle(order)
    lookup = dict(calls)
    samples = []
    started = time.perf_counter_ns()
    for name in order:
        restore()
        elapsed = _call_ns(lookup[name])
        samples.append({"name": name, "host_ns": elapsed})
    occupied = (time.perf_counter_ns() - started) / 1e9
    medians = {}
    for name, _fn in calls:
        medians[name] = _median([row["host_ns"] for row in samples if row["name"] == name])
    return {"order": order, "samples": samples, "medians_ns": medians, "occupied_s": occupied}


def _aa(reference, tensors, snapshot, rng: random.Random) -> list[float]:
    gaps = []
    calls = [("a", lambda: reference(*tensors)), ("b", lambda: reference(*tensors))]

    def restore():
        _restore(reference, snapshot)

    for _ in range(WARMUP):
        restore()
        reference(*tensors)
    _sync()
    for _ in range(AA_BLOCKS):
        block = _block(calls, rng, restore)
        if block["medians_ns"]["a"] <= 0 or block["medians_ns"]["b"] <= 0:
            continue
        gaps.append(abs(math.log(block["medians_ns"]["a"] / block["medians_ns"]["b"])))
    return gaps


def measure_session(run: Path, op_id: str, session: str, device: str) -> dict:
    import torch

    torch.npu.set_device(device)
    contracts = {row["op_id"]: row for row in read_jsonl(run / "p0/contracts.jsonl")}
    contract = contracts[op_id]
    reuse = {row["op_id"]: row for row in _read_csv(run / "p2/reuse.csv")}
    decision = reuse[op_id]
    if decision["decision"] != "reuse":
        raise SystemExit(f"{op_id} is {decision['decision']}; timing stays locked")
    members = [
        row for row in read_jsonl(run / "p2/candidates.jsonl")
        if row["group_id"] == decision["source_group_id"]
    ]
    members.sort(key=lambda row: int(row["session_index"]))
    if len(members) < 2:
        raise SystemExit(f"{op_id} does not have two mapped members")
    reference_module = _load_module(Path(contract["reference_path"]) if False else _bench(contract), "ref_mod")
    train = bool((contract.get("generation") or {}).get("nondeterministic"))
    init_args = contract["inputs"][0].get("init_args") or []
    points = [row for row in contract["inputs"] if row.get("role", "performance") == "performance"]
    rng = random.Random(20261215 + (0 if session == "A" else 1) + sum(ord(ch) for ch in op_id))
    report = {
        "schema_version": SCHEMA_VERSION,
        "op_id": op_id,
        "session": session,
        "device": device,
        "group_id": decision["source_group_id"],
        "members": [],
        "block_s": {},
        "check_s": {},
        "compile_s": 0.0,
        "aa": {},
        "complete": False,
    }
    built = []
    compile_started = time.perf_counter_ns()
    reference = _construct(reference_module, "Model", init_args, device, train)
    snapshot = {key: value.detach().clone() for key, value in reference.state_dict().items()}
    for member in members:
        code = Path(member["artifact_path"]) / "output/kernel_code.py" if member.get("artifact_path") else None
        item = {
            "candidate_id": member["candidate_id"],
            "session_index": member["session_index"],
            "status": {},
            "max_error": {},
            "detail": {},
            "blocks": {},
        }
        if code is None or not code.is_file():
            for point in points:
                item["status"][point["input_id"]] = "invalid"
            report["members"].append(item)
            built.append(None)
            continue
        try:
            module = _load_module(code, "cand_" + member["candidate_id"].replace("-", "_"))
            model = _construct(module, "ModelNew", init_args, device, train)
            item["weight_sync"] = _copy_matching_state(reference, model)
            built.append((model, {key: value.detach().clone() for key, value in model.state_dict().items()}))
        except Exception as exc:  # noqa: BLE001
            item["detail"]["load"] = f"{type(exc).__name__}: {exc}"
            for point in points:
                item["status"][point["input_id"]] = "compile_fail"
            built.append(None)
        report["members"].append(item)
    report["compile_s"] = (time.perf_counter_ns() - compile_started) / 1e9
    if session == "A" and decision["role"] == "pilot":
        for input_id in COMMON_INPUTS:
            point = next(row for row in points if row["input_id"] == input_id)
            tensors = _build_tensors(point, device)
            report["aa"][input_id] = _aa(reference, tensors, snapshot, rng)
            _release_cache()
    for point in points:
        input_id = point["input_id"]
        tensors = _build_tensors(point, device)
        check_started = time.perf_counter_ns()
        passing = []
        for item, loaded in zip(report["members"], built, strict=True):
            if loaded is None:
                continue
            model, cand_snapshot = loaded
            status, error, detail = _forward_status(reference, model, tensors, snapshot, int(point["seed"]))
            if status == "wrong":
                status_2, error_2, detail_2 = _forward_status(reference, model, tensors, snapshot, int(point["seed"]))
                if status_2 == "reference_failed":
                    status, detail = "unknown", detail_2
                elif status_2 == "pass":
                    status, error, detail = "unknown", error_2, "correctness_disagreed_on_retry"
                else:
                    error = error_2
                    detail = detail or detail_2
            item["status"][input_id] = status
            item["max_error"][input_id] = None if error == float("inf") else error
            if detail:
                item["detail"][input_id] = detail[:500]
            if status == "pass":
                passing.append((item, model, cand_snapshot))
        report["check_s"][input_id] = (time.perf_counter_ns() - check_started) / 1e9
        if not passing:
            report["block_s"][input_id] = []
            continue
        calls = [("ref", lambda tensors=tensors: reference(*tensors))]
        for index, (item, model, _snap) in enumerate(passing):
            calls.append((item["candidate_id"], lambda model=model, tensors=tensors: model(*tensors)))

        def restore_all(passing=passing, reference=reference, snapshot=snapshot):
            _restore(reference, snapshot)
            for _item, model, cand_snapshot in passing:
                _restore(model, cand_snapshot)

        for _ in range(WARMUP):
            restore_all()
            reference(*tensors)
            for _item, model, _snap in passing:
                model(*tensors)
        _sync()
        block_costs = []
        for block_id in range(BLOCKS):
            block = _block(calls, rng, restore_all)
            block_costs.append(block["occupied_s"])
            ref_ns = block["medians_ns"]["ref"]
            for item, _model, _snap in passing:
                cand_ns = block["medians_ns"][item["candidate_id"]]
                if ref_ns <= 0 or cand_ns <= 0:
                    item["blocks"].setdefault(input_id, [])
                    continue
                item["blocks"].setdefault(input_id, []).append(math.log(ref_ns / cand_ns))
            block["block_id"] = block_id
            report.setdefault("raw_blocks", {}).setdefault(input_id, []).append(block)
        report["block_s"][input_id] = block_costs
        _release_cache()
    for item in report["members"]:
        item.pop("snapshot", None)
    report["complete"] = True
    return report


def _bench(contract: dict) -> Path:
    return Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench") / contract["op_id"]


def _destination(run: Path, op_id: str, session: str) -> Path:
    safe = op_id.replace("/", "_")
    return run / "p2/sessions" / safe / f"{session}.json"


def _assert_device_idle() -> None:
    proc = subprocess.run(["npu-smi", "info"], text=True, capture_output=True)
    text = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0:
        raise SystemExit(text[-2000:])
    if text.lower().count("no running processes found") < 8:
        raise SystemExit("npu-smi shows a compute process; this round will not start")


def launch(run: Path, device: str, roles: set[str]) -> dict:
    _assert_device_idle()
    rows = [row for row in _read_csv(run / "p2/reuse.csv") if row["decision"] == "reuse" and row["role"] in roles]
    results = []
    for row in rows:
        for session in ("A", "B"):
            dest = _destination(run, row["op_id"], session)
            if dest.is_file():
                payload = json.loads(dest.read_text(encoding="utf-8"))
                if payload.get("complete"):
                    results.append({"op_id": row["op_id"], "session": session, "status": "cached"})
                    continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--worker", "--run", str(run), "--op", row["op_id"], "--session", session, "--device", device,
            ]
            status = "failed"
            for attempt in (1, 2):
                proc = subprocess.run(command, text=True, capture_output=True)
                if proc.returncode == 0 and dest.is_file():
                    status = "measured"
                    break
                tail = (proc.stderr or proc.stdout or "")[-2000:]
                dest.with_suffix(f".attempt{attempt}.log").write_text(tail, encoding="utf-8")
            results.append({"op_id": row["op_id"], "session": session, "status": status})
            print(json.dumps(results[-1]), flush=True)
    return {"measured": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--roles", default="pilot")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--op", default="")
    parser.add_argument("--session", default="A")
    args = parser.parse_args()
    if args.worker:
        try:
            report = measure_session(args.run, args.op, args.session, args.device)
        except Exception:
            traceback.print_exc()
            raise
        dest = _destination(args.run, args.op, args.session)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_suffix(".tmp")
        temporary.write_text(json.dumps(report) + "\n", encoding="utf-8")
        os.replace(temporary, dest)
        return
    summary = launch(args.run, args.device, set(args.roles.split(",")))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
