"""Parent/child paired measurement for Q2.

Reuses p2_measure timing and correctness helpers. A-segment runs only the
CPU fake backend. Live NPU measurement stays locked until B-segment authorization.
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
from pathlib import Path

from experiments.edit_credit.io_util import utc_now, write_json
from experiments.edit_credit.score_edits import score_edit
from experiments.verification_budget import p2_measure

EDIT = Path(__file__).resolve().parent
TIMEOUT_S = 600
BLOCKS = p2_measure.BLOCKS
WARMUP = p2_measure.WARMUP
REPS = p2_measure.REPS
INTERLEAVE = ("reference", "parent", "child")


class FakeBackend:
    """CPU stand-in for KernelGYM/NPU. Never executes candidate kernels."""

    name = "fake"

    def __init__(self, script: dict | None = None):
        self.script = script or {}
        self.calls = []

    def idle(self, device: str) -> dict:
        busy = set(self.script.get("busy_devices") or [])
        return {
            "device": device,
            "idle": device not in busy,
            "machine": self.script.get("machine") or {"note": "fake backend"},
        }

    def free_hbm_bytes(self, device: str) -> int:
        return int(self.script.get("free_hbm_bytes") or 32 * 1024**3)

    def correctness(self, role: str, shape: str) -> str:
        table = (self.script.get("status") or {}).get(role) or {}
        return table.get(shape, "pass")

    def timed_call(self, role: str, shape: str) -> float:
        self.calls.append((role, shape))
        times = (self.script.get("time_ns") or {}).get(role) or {}
        base = float(times.get(shape, {"reference": 1000.0, "parent": 1200.0, "child": 900.0}[role]))
        delay = float(self.script.get("sleep_s") or 0.0)
        if delay:
            time.sleep(delay)
        if self.script.get("crash_on") == role:
            raise RuntimeError("device_crash")
        return base


class NpuBackend:
    name = "npu"

    def idle(self, device: str) -> dict:
        proc = subprocess.run(["npu-smi", "info"], text=True, capture_output=True)
        text = f"{proc.stdout}\n{proc.stderr}"
        # Only the authorized card must be idle. Record the whole-machine snapshot.
        idle = True
        marker = f"NPU {device.split(':')[-1]}"
        if proc.returncode != 0:
            idle = False
        elif "no running processes found" not in text.lower() and marker.lower() in text.lower():
            idle = "process" not in text.lower()
        return {"device": device, "idle": idle, "machine": {"npu_smi_tail": text[-1500:]}}

    def free_hbm_bytes(self, device: str) -> int:
        return 32 * 1024**3

    def correctness(self, role: str, shape: str) -> str:
        raise RuntimeError("NPU correctness requires B-segment authorization")

    def timed_call(self, role: str, shape: str) -> float:
        raise RuntimeError("NPU timing requires B-segment authorization")


def estimate_peak_bytes(point: dict) -> int:
    numel = 0
    for tensor in point.get("tensors") or []:
        count = 1
        for dim in tensor.get("shape") or []:
            count *= int(dim)
        numel += count
    expected = (point.get("expected_output") or {}).get("shape") or []
    out = 1
    for dim in expected:
        out *= int(dim)
    # input + output + one intermediate buffer, fp32
    return int((numel + out + numel) * 4)


def allow_s0(point: dict, free_hbm_bytes: int) -> tuple[bool, str]:
    peak = estimate_peak_bytes(point)
    if peak > 0.70 * free_hbm_bytes:
        return False, f"peak_bytes={peak} exceeds 70% of free HBM {free_hbm_bytes}"
    return True, f"peak_bytes={peak}"


def assert_authorized_card_idle(backend, device: str) -> dict:
    snapshot = backend.idle(device)
    if not snapshot.get("idle"):
        raise RuntimeError(f"authorized device {device} is not idle")
    return snapshot


def measure_edit(record: dict, *, backend, delta: float = 0.0, timeout_s: float = TIMEOUT_S) -> dict:
    started = time.perf_counter()
    shapes = list(record.get("shapes") or [])
    device = record.get("device") or "cpu"
    snapshot = assert_authorized_card_idle(backend, device)
    parent_status = {}
    child_status = {}
    d_map = {}
    complete_blocks = 0
    low_blocks = False
    crash = False
    timed_out = False
    interleave_log = []

    points = record.get("points") or [{"input_id": shape, "tensors": [{"shape": [8, 8]}], "expected_output": {"shape": [8, 8]}} for shape in shapes]
    point_by_id = {point["input_id"]: point for point in points}

    for shape in shapes:
        if time.perf_counter() - started > timeout_s:
            timed_out = True
            break
        point = point_by_id.get(shape) or {"input_id": shape, "tensors": [{"shape": [1]}], "expected_output": {"shape": [1]}}
        if shape == "s0" or shape == record.get("s0"):
            allowed, reason = allow_s0(point, backend.free_hbm_bytes(device))
            if not allowed:
                parent_status[shape] = "unknown"
                child_status[shape] = "unknown"
                record = dict(record)
                record["s0_unknown"] = True
                record["s0_unknown_reason"] = reason
                continue
        try:
            p_status = backend.correctness("parent", shape)
            c_status = backend.correctness("child", shape)
        except Exception:
            crash = True
            parent_status[shape] = "crash"
            child_status[shape] = "crash"
            break
        parent_status[shape] = p_status
        child_status[shape] = c_status
        if p_status != "pass" or c_status != "pass":
            continue
        # Warmup, then interleaved reference/parent/child blocks.
        for _ in range(WARMUP):
            for role in INTERLEAVE:
                backend.timed_call(role, shape)
        block_ds = []
        n_blocks = int(record.get("blocks") or BLOCKS)
        for block_id in range(n_blocks):
            if time.perf_counter() - started > timeout_s:
                timed_out = True
                break
            samples = {role: [] for role in INTERLEAVE}
            order = []
            for _rep in range(REPS):
                for role in INTERLEAVE:
                    order.append(role)
                    try:
                        samples[role].append(backend.timed_call(role, shape))
                    except Exception:
                        crash = True
                        break
                if crash:
                    break
            interleave_log.append({"shape": shape, "block_id": block_id, "order": order})
            if crash:
                break
            parent_med = p2_measure._median(samples["parent"])
            child_med = p2_measure._median(samples["child"])
            if parent_med > 0 and child_med > 0:
                block_ds.append(math.log(parent_med / child_med))
                complete_blocks += 1
        if crash or timed_out:
            break
        if block_ds:
            d_map[shape] = p2_measure._median(block_ds)

    if timed_out and complete_blocks >= 2:
        low_blocks = True
    elif timed_out:
        low_blocks = True

    scored_record = {
        "parent": {"status": parent_status, "s0_status": parent_status.get("s0", parent_status.get(record.get("s0")))},
        "child": {"status": child_status, "s0_status": child_status.get("s0", child_status.get(record.get("s0"))), "decoy_kernel": record.get("decoy_kernel")},
        "shapes": shapes,
        "s0": record.get("s0") or "s0",
        "s0_unknown": bool(record.get("s0_unknown")),
        "d": d_map,
        "decoy_kernel": record.get("decoy_kernel"),
        "low_blocks": low_blocks and complete_blocks < 2,
        "complete_blocks": complete_blocks,
    }
    if crash:
        scored_record["parent"]["status"] = {shape: "crash" for shape in shapes}
        scored_record["child"]["status"] = {shape: "crash" for shape in shapes}
    scored = score_edit(scored_record, delta=delta)
    return {
        "created_utc": utc_now(),
        "mode": "parent_child_paired",
        "interleave": list(INTERLEAVE),
        "backend": backend.name,
        "npu_used": backend.name == "npu",
        "candidate_code_executed": False if backend.name == "fake" else True,
        "device_snapshot": snapshot,
        "complete_blocks": complete_blocks,
        "low_blocks": low_blocks,
        "timed_out": timed_out,
        "elapsed_s": time.perf_counter() - started,
        "record": scored_record,
        "score": scored,
        "interleave_log_head": interleave_log[:2],
        "p2_measure_reused": ["_median", "BLOCKS", "WARMUP", "REPS"],
    }


def launch_isolated(record: dict, *, backend_name: str = "fake", timeout_s: float = TIMEOUT_S) -> dict:
    command = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--worker",
        "--backend",
        backend_name,
        "--record-json",
        json.dumps(record),
        "--timeout",
        str(timeout_s),
    ]
    proc = subprocess.run(command, text=True, capture_output=True, timeout=timeout_s + 30)
    if proc.returncode != 0:
        return {"status": "worker_failed", "stderr": (proc.stderr or "")[-2000:], "npu_used": False}
    return json.loads(proc.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--record-json", default="")
    parser.add_argument("--out", type=Path, default=EDIT / "q2/dry_measure.json")
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--backend", default="fake", choices=["fake", "npu"])
    parser.add_argument("--allow-npu", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--timeout", type=float, default=TIMEOUT_S)
    parser.add_argument("--isolate", action="store_true")
    args = parser.parse_args()
    if args.backend == "npu" or args.allow_npu or os.environ.get("V5_Q2_MEASURE") == "1":
        raise SystemExit("B-segment authorization table is empty. Refusing to occupy NPU.")
    record = {}
    if args.record_json:
        record = json.loads(args.record_json)
    elif args.record:
        record = json.loads(args.record.read_text(encoding="utf-8"))
    backend = FakeBackend(record.get("fake_script") or {})
    if args.isolate and not args.worker:
        payload = launch_isolated(record, backend_name="fake", timeout_s=args.timeout)
    else:
        payload = measure_edit(record, backend=backend, delta=args.delta, timeout_s=args.timeout)
    if args.worker:
        print(json.dumps(payload, ensure_ascii=False))
        return
    write_json(args.out, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
