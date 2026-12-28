"""Parent/child paired measurement for Q2.

``measure_edit`` holds the control flow and is shared by every backend, so the
unit tests on ``FakeBackend`` cover the same path the NPU run takes.

Order of work inside one process: correctness on every shape first, then timing
only where it can change the score. An edit whose parent or child fails anywhere
never needs a stopwatch, and that is most of them.

``launch_isolated`` runs one edit per process. If the process dies, the progress
file says which role was running. The same role dying twice on the same shape,
while the reference still runs, is a reproducible candidate failure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.edit_credit import authorization  # noqa: E402
from experiments.edit_credit.io_util import read_json, utc_now, write_json  # noqa: E402
from experiments.edit_credit.score_edits import CRASH, FAIL, PASS, STRATA, UNKNOWN, score_edit  # noqa: E402
from experiments.verification_budget import p2_measure  # noqa: E402

EDIT = Path(__file__).resolve().parent
BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")
TIMEOUT_S = 600
BLOCKS = p2_measure.BLOCKS
WARMUP = p2_measure.WARMUP
REPS = p2_measure.REPS
MIN_BLOCKS = 2
HBM_FRACTION = 0.70
# Train-mode dropout draws its own mask, so no kernel can match the reference.
EVAL_MODE_OPS = {"level3/6_Matmul_Dropout_Softmax.py"}


class FakeBackend:
    """CPU stand-in for the NPU. Never executes candidate kernels."""

    name = "fake"

    def __init__(self, script: dict | None = None):
        self.script = script or {}
        self.calls = []

    def idle(self, device: str) -> dict:
        busy = set(self.script.get("busy_devices") or [])
        return {"device": device, "idle": device not in busy, "machine": {"note": "fake backend"}}

    def free_hbm_bytes(self) -> int:
        return int(self.script.get("free_hbm_bytes") or 32 * 1024**3)

    def prepare(self, record: dict) -> dict:
        return {}

    def load_point(self, point: dict) -> None:
        self.shape = point["input_id"]

    def release(self) -> None:
        self.shape = None

    def correctness(self, role: str) -> tuple[str, str]:
        if [role, self.shape] in (self.script.get("die_on") or []):
            os._exit(9)
        if role == "reference":
            return (self.script.get("status") or {}).get("reference", {}).get(self.shape, PASS), ""
        return (self.script.get("status") or {}).get(role, {}).get(self.shape, PASS), ""

    def timed_call(self, role: str) -> float:
        self.calls.append((role, self.shape))
        if self.script.get("sleep_s"):
            time.sleep(float(self.script["sleep_s"]))
        default = {"reference": 1000.0, "parent": 1200.0, "child": 900.0}[role]
        return float((self.script.get("time_ns") or {}).get(role, {}).get(self.shape, default))


class TorchBackend:
    """Runs real kernels on one device. ``cpu`` exists to test this class itself."""

    def __init__(self, device: str):
        import torch

        self.torch = torch
        self.device = device
        self.npu = device.startswith("npu")
        self.name = "npu" if self.npu else "cpu"
        if self.npu:
            import torch_npu  # noqa: F401

            torch.npu.set_device(device)
        self.models: dict = {}
        self.snapshots: dict = {}
        self.load_errors: dict = {}

    def _sync(self) -> None:
        if self.npu:
            self.torch.npu.synchronize()

    def idle(self, device: str) -> dict:
        """Only the authorized card has to be idle; the rest is recorded."""
        if not self.npu:
            return {"device": device, "idle": True, "machine": {}}
        free, total = self.torch.npu.mem_get_info(device)
        smi = subprocess.run(["npu-smi", "info"], text=True, capture_output=True)
        used = 1.0 - free / total
        return {
            "device": device,
            "idle": used < 0.15,
            "machine": {"used_fraction": used, "npu_smi_tail": (smi.stdout or smi.stderr)[-1500:]},
        }

    def free_hbm_bytes(self) -> int:
        return int(self.torch.npu.mem_get_info(self.device)[0]) if self.npu else 8 * 1024**3

    def prepare(self, record: dict) -> dict:
        """Build all roles. A candidate that cannot load fails on every shape."""
        train = record["op_id"] not in EVAL_MODE_OPS
        init_args = record.get("init_args") or []
        specs = {
            "reference": (Path(record.get("reference_path") or BENCH / record["op_id"]), "Model"),
            "parent": (record.get("parent_code"), "ModelNew"),
            "child": (record.get("child_code"), "ModelNew"),
        }
        info = {"module_mode": "train" if train else "eval", "weight_sync": {}}
        for role, (path, class_name) in specs.items():
            if path is None:
                continue
            if role != "reference" and record.get("kind") == "aa":
                path, class_name = specs["reference"]
            path = Path(path)
            if not path.is_file():
                raise FileNotFoundError(f"{role} code is missing: {path}")
            try:
                module = p2_measure._load_module(path, f"q2_{role}")
                self.torch.manual_seed(0)
                model = p2_measure._construct(module, class_name, init_args, self.device, train)
                if role != "reference":
                    info["weight_sync"][role] = p2_measure._copy_matching_state(self.models["reference"], model)
            except Exception as exc:  # noqa: BLE001
                if role == "reference":
                    raise
                self.load_errors[role] = f"load: {type(exc).__name__}: {exc}"
                continue
            self.models[role] = model
            self.snapshots[role] = {key: value.detach().clone() for key, value in model.state_dict().items()}
        return info

    def load_point(self, point: dict) -> None:
        self.point = point
        self.tensors = p2_measure._build_tensors(point, self.device)
        self.expected = None

    def release(self) -> None:
        self.tensors = self.expected = None
        if self.npu:
            self.torch.npu.empty_cache()

    def _run(self, role: str):
        self.models[role].load_state_dict(self.snapshots[role])
        self.torch.manual_seed(int(self.point["seed"]))
        with self.torch.no_grad():
            output = self.models[role](*self.tensors)
        self._sync()
        return output

    def correctness(self, role: str) -> tuple[str, str]:
        if role == "reference":
            try:
                self.expected = self._run("reference")
            except Exception as exc:  # noqa: BLE001
                return UNKNOWN, f"reference: {type(exc).__name__}: {exc}"
            return PASS, ""
        if role in self.load_errors:
            return FAIL, self.load_errors[role]
        verdicts, detail = [], ""
        for _ in range(2):
            try:
                ok, error = p2_measure._close(self._run(role), self.expected)
                detail = "" if ok else f"max_error={error}"
            except Exception as exc:  # noqa: BLE001
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            if ok and not verdicts:
                return PASS, ""
            verdicts.append(ok)
        if verdicts[1]:
            return UNKNOWN, "correctness_disagreed_on_retry"
        return FAIL, detail[:500]

    def timed_call(self, role: str) -> float:
        self.models[role].load_state_dict(self.snapshots[role])
        self._sync()
        started = time.perf_counter_ns()
        with self.torch.no_grad():
            self.models[role](*self.tensors)
        self._sync()
        return float(time.perf_counter_ns() - started)


def estimate_peak_bytes(point: dict) -> int:
    """Inputs, one same-size intermediate, and the two outputs being compared."""
    inputs = sum(math.prod(int(dim) for dim in tensor.get("shape") or []) for tensor in point.get("tensors") or [])
    output = math.prod(int(dim) for dim in (point.get("expected_output") or {}).get("shape") or [])
    return int((2 * inputs + 2 * output) * 4)


def allow_point(point: dict, free_hbm_bytes: int) -> tuple[bool, str]:
    peak = estimate_peak_bytes(point)
    if peak > HBM_FRACTION * free_hbm_bytes:
        return False, f"peak_bytes={peak} exceeds {HBM_FRACTION:.0%} of free HBM {free_hbm_bytes}"
    return True, f"peak_bytes={peak}"


def _is_perf(shape: str) -> bool:
    return str(shape).split("-", 1)[0] in STRATA


def measure_edit(
    record: dict,
    *,
    backend,
    delta: float = 0.0,
    timeout_s: float = TIMEOUT_S,
    progress: dict | None = None,
    save=lambda payload: None,
) -> dict:
    """Measure one edit, or one version when ``record`` has no parent.

    ``progress`` carries finished shapes over from a process that died.
    """
    started = time.perf_counter()
    device = record.get("device") or "cpu"
    snapshot = backend.idle(device)
    if not snapshot.get("idle"):
        raise RuntimeError(f"authorized device {device} is not idle")

    shapes = list(record["shapes"])
    points = {point["input_id"]: point for point in record["points"]}
    s0 = record.get("s0") or "s0"
    roles = ["child"] if record.get("kind") == "version" else ["parent", "child"]
    state = progress if progress is not None else {}
    status = state.setdefault("status", {})
    detail = state.setdefault("detail", {})
    for role in ("reference", *roles):
        status.setdefault(role, {})
        detail.setdefault(role, {})

    def mark(phase: str | None, role: str | None = None, shape: str | None = None) -> None:
        state["running"] = {"phase": phase, "role": role, "shape": shape} if phase else None
        save(state)

    def out_of_time() -> bool:
        return time.perf_counter() - started > timeout_s

    mark("prepare")
    info = backend.prepare(record)
    timed_out = False

    for shape in shapes:
        if all(shape in status[role] for role in roles):
            continue
        if out_of_time():
            timed_out = True
            break
        allowed, reason = allow_point(points[shape], backend.free_hbm_bytes())
        if not allowed:
            for role in roles:
                status[role][shape], detail[role][shape] = UNKNOWN, reason
            continue
        mark("correctness", "reference", shape)
        try:
            backend.load_point(points[shape])
            verdict = backend.correctness("reference")
        except Exception as exc:  # noqa: BLE001
            verdict = (UNKNOWN, f"input: {type(exc).__name__}: {exc}")
        status["reference"][shape], detail["reference"][shape] = verdict
        for role in roles:
            if shape in status[role]:
                continue
            if verdict[0] != PASS:
                status[role][shape], detail[role][shape] = UNKNOWN, "reference_failed"
                continue
            mark("correctness", role, shape)
            status[role][shape], detail[role][shape] = backend.correctness(role)
        backend.release()
        mark(None)

    def both_pass(shape: str) -> bool:
        return all(status[role].get(shape) == PASS for role in roles)

    perf = [shape for shape in shapes if _is_perf(shape)]
    timed: list[str] = []
    if len(roles) == 2 and not timed_out:
        if perf and all(both_pass(shape) for shape in perf):
            timed = list(perf)
        if s0 in shapes and both_pass(s0) and s0 not in timed:
            timed.append(s0)

    d_map, block_d, order_head = {}, {}, []
    n_blocks = int(record.get("blocks") or BLOCKS)
    for shape in timed:
        if out_of_time():
            timed_out = True
            break
        mark("timing", None, shape)
        backend.load_point(points[shape])
        for _ in range(WARMUP):
            for role in ("reference", "parent", "child"):
                backend.timed_call(role)
        values = []
        for _block in range(n_blocks):
            if out_of_time():
                timed_out = True
                break
            samples = {"reference": [], "parent": [], "child": []}
            for rep in range(REPS):
                # Swap parent and child every repetition so neither always runs second.
                pair = ("parent", "child") if rep % 2 == 0 else ("child", "parent")
                for role in ("reference", *pair):
                    samples[role].append(backend.timed_call(role))
                    if len(order_head) < 6:
                        order_head.append(role)
            medians = {role: p2_measure._median(rows) for role, rows in samples.items()}
            if medians["parent"] > 0 and medians["child"] > 0:
                values.append(math.log(medians["parent"] / medians["child"]))
        block_d[shape] = values
        if len(values) >= min(MIN_BLOCKS, n_blocks):
            d_map[shape] = p2_measure._median(values)
        backend.release()
    mark(None)

    low_blocks = any(len(block_d.get(shape, [])) < n_blocks for shape in timed)
    scored_record = {
        "parent": {"status": status["parent"]} if len(roles) == 2 else {},
        "child": {"status": status["child"], "decoy_kernel": record.get("decoy_kernel")},
        "shapes": shapes,
        "s0": s0,
        "s0_unknown": status["child"].get(s0, UNKNOWN) == UNKNOWN,
        "d": d_map,
        "low_blocks": low_blocks,
        "complete_blocks": min((len(block_d.get(shape, [])) for shape in timed), default=0),
    }
    if not timed:
        scored_record["low_blocks"] = False
    return {
        "created_utc": utc_now(),
        "job_id": record.get("job_id"),
        "kind": record.get("kind") or "edit",
        "backend": backend.name,
        "npu_used": backend.name == "npu",
        "candidate_code_executed": backend.name != "fake",
        "device_snapshot": snapshot,
        "prepare": info,
        "timed_out": timed_out,
        "low_blocks": scored_record["low_blocks"],
        "elapsed_s": time.perf_counter() - started,
        "point_times": getattr(backend, "point_times", None),
        "status": status,
        "detail": detail,
        "block_d": block_d,
        "order_head": order_head,
        "record": scored_record,
        "score": score_edit(scored_record, delta=delta),
    }


def _absorb_death(state: dict, deaths: dict) -> bool:
    """Turn a repeated death into a verdict. False means the job cannot go on."""
    running = state.get("running") or {}
    phase, role, shape = running.get("phase"), running.get("role"), running.get("shape")
    key = f"{phase}:{role}:{shape}"
    deaths[key] = deaths.get(key, 0) + 1
    if deaths[key] < 2:
        return True
    if phase != "correctness" or role is None:
        return False
    if role == "reference":
        for other in state["status"]:
            state["status"][other][shape] = UNKNOWN
    else:
        state["status"][role][shape] = CRASH
        state["detail"][role][shape] = "process died twice while this role was running"
    return True


def launch_isolated(
    record: dict, *, backend_name: str = "fake", timeout_s: float = TIMEOUT_S, work: Path | None = None
) -> dict:
    """Run one edit in its own process and resume past shapes that kill it."""
    import tempfile

    work = work or Path(tempfile.mkdtemp(prefix="q2_"))
    work.mkdir(parents=True, exist_ok=True)
    job, state_path, out = work / "job.json", work / "progress.json", work / "result.json"
    write_json(job, record)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", "--backend", backend_name]
    command += ["--job", str(job), "--progress", str(state_path), "--out", str(out), "--timeout", str(timeout_s)]
    deaths: dict = {}
    stderr = ""
    for _attempt in range(2 * len(record["shapes"]) + 2):
        out.unlink(missing_ok=True)
        try:
            proc = subprocess.run(command, text=True, capture_output=True, timeout=timeout_s + 120)
            stderr = (proc.stderr or "")[-2000:]
            if proc.returncode == 0 and out.is_file():
                return {**read_json(out), "deaths": deaths}
        except subprocess.TimeoutExpired:
            return {"job_id": record.get("job_id"), "error": "hung", "deaths": deaths}
        state = read_json(state_path) if state_path.is_file() else {}
        if not state.get("status") or not _absorb_death(state, deaths):
            break
        write_json(state_path, state)
    return {"job_id": record.get("job_id"), "error": "worker_failed", "stderr": stderr, "deaths": deaths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="fake", choices=["fake", "cpu", "npu"])
    parser.add_argument("--timeout", type=float, default=TIMEOUT_S)
    args = parser.parse_args()
    record = read_json(args.job)
    if args.backend == "npu" and record.get("segment"):
        authorization.require(record["segment"], record["device"])
    if args.backend == "fake":
        backend = FakeBackend(record.get("fake_script"))
    elif record.get("backend_class") == "pilot":
        from experiments.edit_credit.cudallm_points import PilotBackend

        backend = PilotBackend(record["device"])
    else:
        backend = TorchBackend(record["device"])
    progress = read_json(args.progress) if args.progress.is_file() else {}
    payload = measure_edit(
        record,
        backend=backend,
        timeout_s=args.timeout,
        progress=progress,
        save=lambda state: write_json(args.progress, state),
    )
    write_json(args.out, payload)


if __name__ == "__main__":
    main()
