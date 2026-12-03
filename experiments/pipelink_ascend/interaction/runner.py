"""Device sessions for the P1 quartet matrix.

Discovery writes the A/A noise threshold and does not compute A/B effects.
Replication reads that file and does not replace it. Analysis is a separate command.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from interaction.design import (  # noqa: E402
    AB_LABELS,
    BLOCKS_PER_SESSION,
    CAPTURES,
    DELTA_FLOOR,
    G_ATOL,
    G_RTOL,
    PLAN_SEED,
    R_ATOL,
    R_EPS,
    R_RTOL,
    SMOKE_ORDER_SEED,
    WARMUP,
    block_effects,
    build_session_schedule,
    classify_quartet,
    decide,
    median,
    percentile,
    session_pattern,
    sha256_json,
    source_hashes,
)
from interaction.inputs import load_inputs  # noqa: E402

PHY_IDS = (2, 3)
CHIP_RE = re.compile(r"\|\s+\d+\s+(\d+)\s+\|\s+\S+\s+\|\s+(\d+)\s+")
PROC_RE = re.compile(r"\|\s+(\d+)\s+(\d+)\s+\|\s+(\d+)\s+\|\s+(\S+)")


class TimeLimit(Exception):
    pass


def _alarm(_signum, _frame):
    raise TimeLimit()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def load_manifest(run: Path, *, refresh_sources: bool) -> dict[str, Any]:
    path = run / "manifest.json"
    manifest = json.loads(path.read_text())
    current = source_hashes()
    if current != manifest.get("source_hashes"):
        if not refresh_sources:
            raise SystemExit("Source hashes differ from manifest.json. The matrix stays on the frozen sources.")
        body = {k: v for k, v in manifest.items() if k != "manifest_hash"}
        body["source_hashes"] = current
        body["manifest_hash"] = sha256_json(body)
        manifest = body
        atomic_json(path, manifest)
        print(f"refreshed manifest_hash {manifest['manifest_hash']}", flush=True)
    protocol = manifest["protocol"]
    expected = {
        "warmup": WARMUP,
        "captures": CAPTURES,
        "blocks": BLOCKS_PER_SESSION,
        "delta_floor": DELTA_FLOOR,
    }
    for key, value in expected.items():
        if protocol[key] != value:
            raise SystemExit(f"manifest protocol {key}={protocol[key]} does not match the collector ({value})")
    return manifest


def npu_text() -> str:
    return subprocess.check_output(["npu-smi", "info"], text=True, timeout=60)


def assert_package_idle() -> None:
    import torch_npu  # noqa: F401

    if not torch.npu.is_available() or torch.npu.device_count() != 1:
        raise SystemExit(
            "P1 requires exactly one visible NPU. Export ASCEND_RT_VISIBLE_DEVICES=0 before this command."
        )
    text = npu_text()
    aicores = {int(phy): int(load) for phy, load in CHIP_RE.findall(text)}
    missing = [phy for phy in PHY_IDS if phy not in aicores]
    if missing:
        raise SystemExit(f"npu-smi did not report phy-id {missing}. Refusing to guess the measurement package.")
    busy = {phy: aicores[phy] for phy in PHY_IDS if aicores[phy] > 0}
    if busy:
        raise SystemExit(f"NPU 1 still has AICore load on phy-id {busy}. Both dies must be idle.")
    for npu, _chip, pid, _name in PROC_RE.findall(text):
        if int(npu) == 1 and int(pid) != os.getpid():
            raise SystemExit(f"NPU 1 already has process {pid}. Both dies must be idle.")
    torch.npu.set_device(0)


def collect_env(run: Path, session: str) -> None:
    import platform
    import importlib.metadata as metadata
    import torch_npu
    import triton

    try:
        triton_ascend = metadata.version("triton_ascend")
    except metadata.PackageNotFoundError:
        triton_ascend = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    payload = {
        "session": session,
        "timestamp": now_iso(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "triton": triton.__version__,
        "triton_ascend": triton_ascend,
        "npu_name": torch.npu.get_device_name(0),
        "npu_count_visible": torch.npu.device_count(),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "commit": commit,
        "npu_smi": npu_text(),
    }
    (run / "artifacts").mkdir(parents=True, exist_ok=True)
    atomic_json(run / "artifacts" / f"env_{session}.json", payload)
    if session == "discovery" or not (run / "env.json").exists():
        atomic_json(run / "env.json", payload)


def cache_files() -> set[str]:
    roots = []
    if os.environ.get("TRITON_CACHE_DIR"):
        roots.append(Path(os.environ["TRITON_CACHE_DIR"]))
    roots.append(Path.home() / ".triton" / "cache")
    found = set()
    for root in roots:
        if not root.exists():
            continue
        found.update(str(path) for path in root.rglob("*") if path.is_file())
    return found


def cache_state(before: set[str], after: set[str]) -> str:
    if not before and not after:
        return "unknown"
    if after - before:
        return "miss"
    return "hit"


def compare(actual: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float) -> tuple[bool, dict[str, Any]]:
    stats: dict[str, Any] = {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "ref_shape": list(ref.shape),
        "ref_dtype": str(ref.dtype),
    }
    if actual.shape != ref.shape or actual.dtype != ref.dtype:
        stats["reason"] = "shape_or_dtype"
        return False, stats
    if not bool(torch.isfinite(actual).all()):
        stats["reason"] = "nonfinite"
        return False, stats
    err = (actual.float() - ref.float()).abs()
    limit = atol + rtol * ref.float().abs()
    ok = bool(torch.all(err <= limit))
    flat = err.reshape(-1).float()
    quantiles = torch.quantile(flat, torch.tensor([0.5, 0.9, 0.99]))
    stats.update({
        "max_abs": float(err.max()),
        "p50": float(quantiles[0]),
        "p90": float(quantiles[1]),
        "p99": float(quantiles[2]),
        "n_fail": int((err > limit).sum()),
        "reason": None if ok else "tolerance",
    })
    return ok, stats


def reference_tensor(run: Path, quartet: dict[str, Any], case: dict[str, Any]) -> torch.Tensor:
    cache = run / "artifacts" / "reference"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{quartet['quartet_id']}_{case['kind']}_{case['seed']}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    if quartet["family"] == "G":
        from targets.gemm_relu import reference
        ref = reference(case["a"], case["b"], case["bias"], "relu")
    else:
        from targets.rmsnorm import reference
        ref = reference(case["x"], case["residual"], case["weight"], R_EPS)
    torch.save(ref, path)
    return ref


def make_launch(cell: dict[str, Any], tensors: dict[str, torch.Tensor]) -> tuple[Callable[[], None], int, list[torch.Tensor]]:
    held: list[torch.Tensor] = []
    if cell["source"].endswith("gemm_cells.py") or cell["label"].startswith("c") and "BLOCK_M" in cell["compile_args"]:
        from interaction.gemm_cells import launch_fused, launch_split

        tile = {key: cell["compile_args"][key] for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K")}
        a, b, bias, y = tensors["a"], tensors["b"], tensors["bias"], tensors["y"]
        if cell["e"] == 0:
            acc = torch.empty(a.shape[0], b.shape[1], dtype=torch.float32, device="npu")
            held.append(acc)

            def launch(a=a, b=b, bias=bias, y=y, acc=acc, tile=tile) -> None:
                launch_split(a, b, bias, y, acc, tile)

            return launch, int(acc.numel() * acc.element_size()), held

        def launch(a=a, b=b, bias=bias, y=y, tile=tile) -> None:
            launch_fused(a, b, bias, y, tile)

        return launch, 0, held

    from interaction.rmsnorm_cells import launch_e0, launch_e1

    block = int(cell["compile_args"]["BLOCK"])
    eps = float(cell["compile_args"]["eps"])
    x, residual, weight, y = tensors["x"], tensors["residual"], tensors["weight"], tensors["y"]
    if cell["e"] == 0:
        def launch(x=x, residual=residual, weight=weight, y=y, eps=eps, block=block) -> None:
            launch_e0(x, residual, weight, y, eps, block)

        return launch, 0, held
    nblocks = math.ceil(x.shape[1] / block)
    partial = torch.empty(x.shape[0], nblocks, dtype=torch.float32, device="npu")
    held.append(partial)

    def launch(x=x, residual=residual, weight=weight, y=y, partial=partial, eps=eps, block=block) -> None:
        launch_e1(x, residual, weight, y, partial, eps, block)

    return launch, int(partial.numel() * partial.element_size()), held


def copy_case(quartet: dict[str, Any], case: dict[str, Any], dest: dict[str, torch.Tensor]) -> None:
    if quartet["family"] == "G":
        dest["a"].copy_(case["a"].npu())
        dest["b"].copy_(case["b"].npu())
        dest["bias"].copy_(case["bias"].npu())
    else:
        dest["x"].copy_(case["x"].npu())
        dest["residual"].copy_(case["residual"].npu())
        dest["weight"].copy_(case["weight"].npu())


def allocate_buffers(quartet: dict[str, Any], case: dict[str, Any]) -> dict[str, torch.Tensor]:
    if quartet["family"] == "G":
        m, k = case["a"].shape
        n = case["b"].shape[1]
        return {
            "a": case["a"].npu().contiguous(),
            "b": case["b"].npu().contiguous(),
            "bias": case["bias"].npu().contiguous(),
            "y": torch.empty(m, n, dtype=torch.float16, device="npu"),
            "_shape": torch.empty(m, k, dtype=torch.float16, device="cpu"),
        }
    m, n = case["x"].shape
    return {
        "x": case["x"].npu().contiguous(),
        "residual": case["residual"].npu().contiguous(),
        "weight": case["weight"].npu().contiguous(),
        "y": torch.empty(m, n, dtype=torch.float16, device="npu"),
    }


def capture_graph(launch: Callable[[], None], warmup: int, captures: int):
    for _ in range(warmup):
        launch()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(captures):
            launch()
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    return graph


def time_graph(graph, captures: int) -> float:
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    torch.npu.synchronize()
    start.record()
    graph.replay()
    end.record()
    torch.npu.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / captures)


def write_attempt(run: Path, row: dict[str, Any]) -> None:
    append_jsonl(run / "attempts.jsonl", row)


def record_cost(run: Path, row: dict[str, Any]) -> None:
    append_jsonl(run / "costs.jsonl", row)


def cost_interval(run: Path, *, session: str, quartet_id: str, phase: str, device: bool, started: float) -> None:
    record_cost(run, {
        "session": session,
        "quartet_id": quartet_id,
        "phase": phase,
        "device": device,
        "t0": started,
        "t1": time.time(),
        "seconds": time.time() - started,
        "device_id": 0,
    })


def verify_cell(run, manifest, quartet, cell, launch, buffers, cases, log) -> tuple[str, str | None, float]:
    atol, rtol = (G_ATOL, G_RTOL) if quartet["family"] == "G" else (R_ATOL, R_RTOL)
    started = time.time()
    device_s = 0.0
    for case in cases:
        ref_started = time.time()
        ref = reference_tensor(run, quartet, case)
        cost_interval(run, session=log["session"], quartet_id=quartet["quartet_id"], phase="reference", device=False, started=ref_started)
        copy_case(quartet, case, buffers)
        device_started = time.time()
        launch()
        torch.npu.synchronize()
        device_s += time.time() - device_started
        ok, stats = compare(buffers["y"].detach().cpu(), ref, atol, rtol)
        log["cases"].append({"kind": case["kind"], "seed": case["seed"], "passed": ok, **stats})
        if not ok:
            failure = run / "artifacts" / "failures"
            failure.mkdir(parents=True, exist_ok=True)
            torch.save({"quartet_id": quartet["quartet_id"], "kind": case["kind"], "seed": case["seed"], "case": {k: v.cpu() for k, v in case.items() if torch.is_tensor(v)}, "actual": buffers["y"].detach().cpu(), "ref": ref}, failure / f"{quartet['quartet_id']}_{cell['label']}_{case['kind']}_{case['seed']}.pt")
            cost_interval(run, session=log["session"], quartet_id=quartet["quartet_id"], phase="verify", device=True, started=time.time() - device_s)
            return "wrong_answer", stats.get("reason") or "tolerance", time.time() - started
    cost_interval(run, session=log["session"], quartet_id=quartet["quartet_id"], phase="verify", device=True, started=time.time() - device_s)
    return "ok", None, time.time() - started


def prepare_graphs(cell_launches, manifest) -> dict[str, Any]:
    warmup = manifest["protocol"]["warmup"]
    captures = manifest["protocol"]["captures"]
    graphs = {}
    for label, launch in cell_launches.items():
        started = time.time()
        graphs[label] = capture_graph(launch, warmup, captures)
        graphs[f"{label}__capture_s"] = time.time() - started
    return graphs


def block_store(run: Path, session: str, quartet_id: str, block_id: int) -> Path:
    return run / "block_store" / session / f"{quartet_id}__{block_id:02d}.json"


def load_schedule(run: Path, manifest: dict[str, Any], session: str, order_seed: int, include_smoke: bool) -> dict[str, Any]:
    path = run / f"schedule_{session}.json"
    if path.exists():
        schedule = json.loads(path.read_text())
        if schedule["order_seed"] != order_seed or schedule["manifest_hash"] != manifest["manifest_hash"]:
            stale = run / "diagnostics" / "stale_schedules"
            stale.mkdir(parents=True, exist_ok=True)
            path.replace(stale / f"{session}-{schedule.get('manifest_hash', 'old')}.json")
        else:
            return schedule
    schedule = build_session_schedule(manifest["quartets"], order_seed, include_smoke=include_smoke)
    schedule["session"] = session
    schedule["manifest_hash"] = manifest["manifest_hash"]
    atomic_json(path, schedule)
    for block in schedule["blocks"]:
        append_jsonl(run / "schedule.jsonl", {
            "type": "block",
            "session": session,
            "manifest_hash": manifest["manifest_hash"],
            "quartet_id": block["quartet_id"],
            "block_id": block["block_id"],
            "cycle_id": block["cycle_id"],
            "order": block["order"],
        })
    append_jsonl(run / "schedule.jsonl", {
        "type": "session",
        "session": session,
        "order_seed": order_seed,
        "manifest_hash": manifest["manifest_hash"],
        "quartet_order": schedule["quartet_order"],
    })
    return schedule


def run_negative_controls(run: Path, manifest: dict[str, Any]) -> None:
    from interaction.gemm_cells import launch_fused
    from interaction.rmsnorm_cells import launch_no_norm

    blob = load_inputs(run, "smoke_g")
    case = next(item for item in blob["cases"] if item["kind"] == "random" and item["seed"] == 11)
    a = case["a"].npu().contiguous()
    b = case["b"].npu().contiguous()
    bias = case["bias"].npu().contiguous()
    y = torch.empty(a.shape[0], b.shape[1], dtype=torch.float16, device="npu")
    zeros = torch.zeros_like(bias)
    tile = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}
    launch_fused(a, b, zeros, y, tile)
    torch.npu.synchronize()
    from targets.gemm_relu import reference as gemm_reference
    ref = gemm_reference(case["a"], case["b"], case["bias"], "relu")
    caught, stats = compare(y.cpu(), ref, G_ATOL, G_RTOL)
    write_attempt(run, {
        "run_id": run.name,
        "quartet_id": "negative_g",
        "session": "smoke",
        "c": 0,
        "e": 1,
        "attempt": 1,
        "source_hash": manifest["source_hashes"]["interaction/gemm_cells.py"],
        "compile_args": {"skip_bias": True, **tile},
        "status": "ok" if caught else "wrong_answer",
        "failure_reason": None if not caught else "detector_missed_skipped_bias",
        "input_seed": 11,
        "compile_s": None,
        "verify_s": None,
        "workspace_bytes": 0,
        "log_path": None,
        "cache_hit": "unknown",
        "max_abs": stats.get("max_abs"),
        "role": "detector",
    })
    if caught:
        raise SystemExit(f"GEMM tolerance did not reject a skipped bias. max_abs={stats.get('max_abs')}")

    blob = load_inputs(run, "smoke_r")
    case = next(item for item in blob["cases"] if item["kind"] == "random" and item["seed"] == 11)
    x = case["x"].npu().contiguous()
    residual = case["residual"].npu().contiguous()
    weight = case["weight"].npu().contiguous()
    y = torch.empty_like(x)
    launch_no_norm(x, residual, weight, y, 1024)
    torch.npu.synchronize()
    from targets.rmsnorm import reference as rms_reference
    ref = rms_reference(case["x"], case["residual"], case["weight"], R_EPS)
    caught, stats = compare(y.cpu(), ref, R_ATOL, R_RTOL)
    write_attempt(run, {
        "run_id": run.name,
        "quartet_id": "negative_r",
        "session": "smoke",
        "c": 0,
        "e": 0,
        "attempt": 1,
        "source_hash": manifest["source_hashes"]["interaction/rmsnorm_cells.py"],
        "compile_args": {"drop_norm": True, "BLOCK": 1024},
        "status": "ok" if caught else "wrong_answer",
        "failure_reason": None if not caught else "detector_missed_dropped_norm",
        "input_seed": 11,
        "compile_s": None,
        "verify_s": None,
        "workspace_bytes": 0,
        "log_path": None,
        "cache_hit": "unknown",
        "max_abs": stats.get("max_abs"),
        "role": "detector",
    })
    if caught:
        raise SystemExit(f"RMSNorm tolerance did not reject a dropped normalization. max_abs={stats.get('max_abs')}")
    print("detectors caught skipped bias and dropped normalization", flush=True)


def evaluate_cell(run, manifest, quartet, cell, cases, timing_case, session, attempt_no) -> tuple[str, Callable[[], None] | None, list[torch.Tensor]]:
    buffers = allocate_buffers(quartet, timing_case)
    copy_case(quartet, timing_case, buffers)
    launch, workspace, held = make_launch(cell, buffers)
    log_path = run / "artifacts" / "logs" / f"{session}_{quartet['quartet_id']}_{cell['label']}_a{attempt_no}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    source_key = cell["source"]
    row = {
        "run_id": run.name,
        "quartet_id": quartet["quartet_id"],
        "session": session,
        "c": cell["c"],
        "e": cell["e"],
        "attempt": attempt_no,
        "source_hash": manifest["source_hashes"].get(source_key),
        "compile_args": cell["compile_args"],
        "status": None,
        "failure_reason": None,
        "input_seed": "11,29,47",
        "compile_s": None,
        "verify_s": None,
        "workspace_bytes": workspace,
        "log_path": str(log_path),
        "cache_hit": "unknown",
        "role": "cell",
    }
    log_body = {"session": session, "cases": []}
    status = "runtime_error"
    reason = None
    compile_started = time.time()
    before = cache_files()
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(manifest["protocol"]["timeout_s"]))
        try:
            launch()
            torch.npu.synchronize()
            row["compile_s"] = time.time() - compile_started
            row["cache_hit"] = cache_state(before, cache_files())
            cost_interval(run, session=session, quartet_id=quartet["quartet_id"], phase="compile", device=True, started=compile_started)
            status, reason, verify_s = verify_cell(run, manifest, quartet, cell, launch, buffers, cases, log_body)
            row["verify_s"] = verify_s
        finally:
            signal.alarm(0)
    except TimeLimit:
        status, reason = "timeout", f"compile/verify exceeded {manifest['protocol']['timeout_s']}s"
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        status = "compile_error" if "Compil" in name else "runtime_error"
        reason = f"{name}: {exc}"
        log_body["traceback"] = traceback.format_exc()
    row["status"] = status
    row["failure_reason"] = reason
    if status == "ok":
        copy_case(quartet, timing_case, buffers)
    log_path.write_text(json.dumps(log_body, indent=2, sort_keys=True) + "\n")
    write_attempt(run, row)
    print(f"{session} {quartet['quartet_id']} {cell['label']} {status}", flush=True)
    if status != "ok":
        return status, None, []
    return status, launch, held


def replay_quartet(run, manifest, quartet, session, launches, schedule_blocks) -> None:
    captures = manifest["protocol"]["captures"]
    graphs = {}
    holders = []
    capture_started = time.time()
    for label, (launch, held) in launches.items():
        holders.extend(held)
        try:
            graphs[label] = capture_graph(launch, manifest["protocol"]["warmup"], captures)
        except Exception as exc:  # noqa: BLE001
            print(f"{session} {quartet['quartet_id']} {label} capture failed: {type(exc).__name__}: {exc}", flush=True)
            graphs[label] = None
    cost_interval(run, session=session, quartet_id=quartet["quartet_id"], phase="capture", device=True, started=capture_started)
    for aa_label, base in (("aa-c0-g0", "c0e0"), ("aa-c0-g1", "c0e0"), ("aa-c1-g0", "c1e0"), ("aa-c1-g1", "c1e0")):
        if launches.get(base) and base in graphs and graphs[base] is not None:
            launch, held = launches[base]
            holders.extend(held)
            try:
                graphs[aa_label] = capture_graph(launch, manifest["protocol"]["warmup"], captures)
            except Exception as exc:  # noqa: BLE001
                print(f"{session} {quartet['quartet_id']} {aa_label} capture failed: {type(exc).__name__}: {exc}", flush=True)
                graphs[aa_label] = None
        else:
            graphs[aa_label] = None
    device_id = int(torch.npu.current_device())
    for block in schedule_blocks:
        path = block_store(run, session, quartet["quartet_id"], block["block_id"])
        partial = path.with_suffix(".partial")
        if path.exists():
            existing = json.loads(path.read_text())
            if existing.get("manifest_hash") == manifest["manifest_hash"]:
                continue
            stale = run / "diagnostics" / "stale"
            stale.mkdir(parents=True, exist_ok=True)
            path.replace(stale / f"{session}_{quartet['quartet_id']}_{block['block_id']}.json")
        if partial.exists():
            diag = run / "diagnostics" / "partial"
            diag.mkdir(parents=True, exist_ok=True)
            partial.replace(diag / f"{session}_{quartet['quartet_id']}_{block['block_id']}.partial")
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps({"started": now_iso(), "block": block}) + "\n")
        samples = []
        replay_started = time.time()
        for step in block["order"]:
            graph = graphs.get(step["graph_id"])
            if graph is None:
                continue
            device_us = time_graph(graph, captures)
            if not math.isfinite(device_us) or device_us <= 0:
                continue
            samples.append({
                "quartet_id": quartet["quartet_id"],
                "session": session,
                "block_id": block["block_id"],
                "position": step["position"],
                "rank": step["rank"],
                "c": step["c"],
                "e": step["e"],
                "control_kind": step["control_kind"],
                "graph_id": step["graph_id"],
                "captures": captures,
                "device_us": device_us,
                "device_id": device_id,
                "timestamp": now_iso(),
            })
        cost_interval(run, session=session, quartet_id=quartet["quartet_id"], phase="replay_block", device=True, started=replay_started)
        ab_ids = [sample["graph_id"] for sample in samples if sample["control_kind"] == "ab"]
        payload = {
            "manifest_hash": manifest["manifest_hash"],
            "session": session,
            "quartet_id": quartet["quartet_id"],
            "block_id": block["block_id"],
            "cycle_id": block["cycle_id"],
            "complete_ab": sorted(ab_ids) == sorted(AB_LABELS),
            "samples": samples,
        }
        atomic_json(path, payload)
        partial.unlink(missing_ok=True)
    del holders
    torch.npu.empty_cache()


def quartet_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {quartet["quartet_id"]: quartet for quartet in manifest["quartets"]}


def cells_for(manifest: dict[str, Any], quartet_id: str) -> list[dict[str, Any]]:
    return [cell for cell in manifest["cells"] if cell["quartet_id"] == quartet_id]


def device_seconds(run: Path, sessions: set[str]) -> float:
    path = run / "costs.jsonl"
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("session") in sessions and row.get("device"):
            total += float(row["seconds"])
    return total


def budget_exhausted(run: Path) -> str | None:
    path = run / "budget.json"
    if not path.exists():
        return None
    budget = json.loads(path.read_text())
    used = device_seconds(run, {"discovery", "replication"})
    if used > float(budget["cap_card_s"]):
        return f"card-second cap {budget['cap_card_s']} reached at {used:.1f}"
    started = budget.get("matrix_wall_start")
    if started is not None and time.time() - float(started) > float(budget["wall_cap_s"]):
        return f"wall cap {budget['wall_cap_s']}s reached"
    return None


def mark_not_executed(run: Path, session: str, quartet_id: str, cells: list[dict[str, Any]], reason: str) -> None:
    path = run / "not_executed.jsonl"
    for cell in cells:
        append_jsonl(path, {
            "session": session,
            "quartet_id": quartet_id,
            "c": cell["c"],
            "e": cell["e"],
            "reason": "not_executed",
            "detail": reason,
        })


def measure_session(run: Path, manifest: dict[str, Any], session: str, order_seed: int, include_smoke: bool) -> None:
    assert_package_idle()
    collect_env(run, session)
    os.environ.setdefault("TRITON_CACHE_DIR", str(run / "triton_cache"))
    schedule = load_schedule(run, manifest, session, order_seed, include_smoke)
    qmap = quartet_map(manifest)
    blocks_by_q: dict[str, list[dict[str, Any]]] = {}
    for block in schedule["blocks"]:
        blocks_by_q.setdefault(block["quartet_id"], []).append(block)
    for quartet_id in schedule["quartet_order"]:
        for block in blocks_by_q[quartet_id]:
            block["order"].sort(key=lambda step: step["position"])
    wall_start = time.time()
    if session == "discovery":
        budget_path = run / "budget.json"
        if budget_path.exists():
            budget = json.loads(budget_path.read_text())
            budget["matrix_wall_start"] = wall_start
            atomic_json(budget_path, budget)
    for index, quartet_id in enumerate(schedule["quartet_order"], start=1):
        reason = budget_exhausted(run) if session in ("discovery", "replication") else None
        quartet = qmap[quartet_id]
        cells = cells_for(manifest, quartet_id)
        if reason:
            mark_not_executed(run, session, quartet_id, cells, reason)
            print(f"{session} stop {quartet_id}: {reason}", flush=True)
            continue
        blob = load_inputs(run, quartet_id)
        timing_case = next(item for item in blob["cases"] if item["kind"] == "random" and item["seed"] == 11)
        launches: dict[str, tuple[Callable[[], None], list[torch.Tensor]]] = {}
        for cell in cells:
            status = "runtime_error"
            launch = None
            held: list[torch.Tensor] = []
            for attempt_no in (1, 2):
                status, launch, held = evaluate_cell(
                    run, manifest, quartet, cell, blob["cases"], timing_case, session, attempt_no
                )
                if status == "ok" or status not in ("runtime_error",):
                    break
                print(f"{session} {quartet_id} {cell['label']} retry after {status}", flush=True)
                torch.npu.synchronize()
            if status == "ok" and launch is not None:
                launches[cell["label"]] = (launch, held)
        if launches:
            replay_quartet(run, manifest, quartet, session, launches, blocks_by_q[quartet_id])
        done = sum(1 for path in (run / "block_store" / session).glob(f"{quartet_id}__*.json")) if (run / "block_store" / session).exists() else 0
        print(f"{session} {index}/{len(schedule['quartet_order'])} {quartet_id} stored_blocks {done}", flush=True)
        torch.npu.empty_cache()
    (run / "artifacts").mkdir(parents=True, exist_ok=True)
    (run / "artifacts" / f"npu_after_{session}.txt").write_text(npu_text())
    rebuild_blocks_jsonl(run)
    print(f"{session} wall_s {time.time() - wall_start:.1f} device_s {device_seconds(run, {session}):.1f}", flush=True)


def rebuild_blocks_jsonl(run: Path) -> None:
    rows = []
    root = run / "block_store"
    if root.exists():
        for path in sorted(root.glob("*/*.json")):
            payload = json.loads(path.read_text())
            rows.extend(payload["samples"])
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    (run / "blocks.jsonl").write_text(text)


def aa_noise(run: Path, session: str) -> dict[str, Any]:
    families: dict[str, list[float]] = {"G": [], "R": []}
    root = run / "block_store" / session
    if not root.exists():
        return {"session": session, "computed_from": "aa_only", "ab_effects_computed": False, "families": {}}
    grouped: dict[tuple[str, int, int], dict[str, float]] = {}
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text())
        family = "G" if payload["quartet_id"].startswith("g_") or payload["quartet_id"] == "smoke_g" else "R"
        if payload["quartet_id"].startswith("smoke_") and session != "smoke":
            continue
        if session != "smoke" and payload["quartet_id"].startswith("smoke_"):
            continue
        for sample in payload["samples"]:
            if sample["control_kind"] != "aa":
                continue
            key = (payload["quartet_id"], payload["block_id"], sample["c"], family)
            grouped.setdefault(key, {})[sample["graph_id"]] = sample["device_us"]
    for (quartet_id, _block, context, family), graphs in grouped.items():
        left = graphs.get(f"aa-c{context}-g0")
        right = graphs.get(f"aa-c{context}-g1")
        if left is None or right is None or left <= 0 or right <= 0:
            continue
        families[family].append(abs(math.log(left / right)))
    out_families = {}
    for family, values in families.items():
        if not values:
            out_families[family] = {"n": 0, "noise_scale": None, "delta": None}
            continue
        noise = percentile(values, 0.95)
        out_families[family] = {
            "n": len(values),
            "noise_scale": noise,
            "delta": max(DELTA_FLOOR, noise),
        }
    return {
        "session": session,
        "computed_from": "aa_only",
        "ab_effects_computed": False,
        "timestamp": now_iso(),
        "families": out_families,
    }


def write_smoke_budget(run: Path) -> None:
    card_s = device_seconds(run, {"smoke"})
    per = card_s / 2.0
    extrapolated = per * 21 * 2
    payload = {
        "smoke_card_s": card_s,
        "smoke_quartets": 2,
        "per_quartet_card_s": per,
        "extrapolated_matrix_card_s": extrapolated,
        "cap_card_s": max(extrapolated * 4.0, extrapolated + 900.0),
        "wall_cap_s": 3 * 3600,
        "formula": "cap = max(4 * smoke_card_s / 2 * 21 * 2, extrapolation + 900). Smoke shapes are smaller than gemm_05; the multiplier covers that and compile cache misses.",
        "tokens": 0,
    }
    atomic_json(run / "budget.json", payload)
    print(
        f"smoke device_s {card_s:.1f} per_quartet {per:.1f} extrapolated_matrix {extrapolated:.1f} cap {payload['cap_card_s']:.1f}",
        flush=True,
    )


def smoke(run: Path) -> None:
    manifest = load_manifest(run, refresh_sources=True)
    run_negative_controls(run, manifest)
    measure_session(run, manifest, "smoke", SMOKE_ORDER_SEED, include_smoke=True)
    write_smoke_budget(run)


def measure(run: Path, session: str, order_seed: int) -> None:
    expected = 1702 if session == "discovery" else 1703
    if order_seed != expected:
        raise SystemExit(f"{session} order seed is frozen at {expected}")
    if not (run / "budget.json").exists():
        raise SystemExit("budget.json is missing. Run smoke before the matrix.")
    if session == "replication" and not (run / "threshold.json").exists():
        raise SystemExit("threshold.json is missing. Finish discovery before replication, and do not compute A/B effects first.")
    manifest = load_manifest(run, refresh_sources=False)
    measure_session(run, manifest, session, order_seed, include_smoke=False)
    if session == "discovery":
        atomic_json(run / "threshold.json", aa_noise(run, "discovery"))
        print("wrote threshold.json from discovery A/A only", flush=True)
    else:
        atomic_json(run / "replication_noise.json", aa_noise(run, "replication"))
        print("wrote replication_noise.json from replication A/A only", flush=True)


def load_block_payloads(run: Path, session: str) -> list[dict[str, Any]]:
    root = run / "block_store" / session
    if not root.exists():
        return []
    return [json.loads(path.read_text()) for path in sorted(root.glob("*.json"))]


def effects_by_quartet(payloads: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for payload in payloads:
        if payload["quartet_id"].startswith("smoke_") or payload["quartet_id"].startswith("negative_"):
            continue
        if not payload.get("complete_ab"):
            continue
        times = {}
        for sample in payload["samples"]:
            if sample["control_kind"] != "ab":
                continue
            times[(sample["c"], sample["e"])] = sample["device_us"]
        if set(times) != {(0, 0), (0, 1), (1, 0), (1, 1)}:
            continue
        d0, d1, interaction = block_effects(times[(0, 0)], times[(0, 1)], times[(1, 0)], times[(1, 1)])
        grouped.setdefault(payload["quartet_id"], []).append({
            "block_id": payload["block_id"],
            "cycle_id": payload["cycle_id"],
            "d0": d0,
            "d1": d1,
            "I": interaction,
        })
    return grouped


def bootstrap_interval(blocks: list[dict[str, Any]], seed: int) -> dict[str, list[float]] | None:
    cycles: dict[int, list[dict[str, Any]]] = {}
    for block in blocks:
        cycles.setdefault(block["cycle_id"], []).append(block)
    usable = [rows for rows in cycles.values() if len(rows) == 4]
    if not usable:
        return None
    rng = random.Random(seed)
    draws = []
    for _ in range(2000):
        chosen = [usable[rng.randrange(len(usable))] for _ in range(len(usable))]
        flat = [item for cycle in chosen for item in cycle]
        draws.append((median([item["d0"] for item in flat]), median([item["d1"] for item in flat])))
    d0s = [item[0] for item in draws]
    d1s = [item[1] for item in draws]
    return {
        "d0": [percentile(d0s, 0.025), percentile(d0s, 0.975)],
        "d1": [percentile(d1s, 0.025), percentile(d1s, 0.975)],
        "n_cycles": len(usable),
    }


def latest_attempts(run: Path, session: str) -> dict[tuple[str, int, int], dict[str, Any]]:
    path = run / "attempts.jsonl"
    found: dict[tuple[str, int, int], dict[str, Any]] = {}
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("session") != session or row.get("role") == "detector":
            continue
        if str(row["quartet_id"]).startswith("negative_"):
            continue
        found[(row["quartet_id"], int(row["c"]), int(row["e"]))] = row
    return found


def not_executed_index(run: Path) -> dict[tuple[str, str, int, int], dict[str, Any]]:
    path = run / "not_executed.jsonl"
    found = {}
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found[(row["session"], row["quartet_id"], int(row["c"]), int(row["e"]))] = row
    return found


def analyze(run: Path) -> None:
    threshold_path = run / "threshold.json"
    if not threshold_path.exists():
        raise SystemExit("threshold.json is missing")
    threshold = json.loads(threshold_path.read_text())
    if threshold.get("computed_from") != "aa_only" or threshold.get("ab_effects_computed") is not False:
        raise SystemExit("threshold.json was not produced from A/A only")
    replication_noise = json.loads((run / "replication_noise.json").read_text()) if (run / "replication_noise.json").exists() else None
    manifest = load_manifest(run, refresh_sources=False)
    discovery = effects_by_quartet(load_block_payloads(run, "discovery"))
    replication = effects_by_quartet(load_block_payloads(run, "replication_rerun" if (run / "block_store" / "replication_rerun").exists() else "replication"))
    repl_session = "replication_rerun" if (run / "block_store" / "replication_rerun").exists() else "replication"
    attempts = {name: latest_attempts(run, name) for name in ("discovery", repl_session)}
    skipped = not_executed_index(run)
    drift = False
    drift_notes = []
    if replication_noise is None:
        drift = True
        drift_notes.append("replication A/A file is missing")
    else:
        for family in ("G", "R"):
            base = threshold["families"].get(family, {})
            follow = replication_noise["families"].get(family, {})
            if base.get("noise_scale") is None or follow.get("noise_scale") is None:
                drift = True
                drift_notes.append(f"{family} A/A noise is missing")
                continue
            if follow["noise_scale"] > 2 * base["noise_scale"]:
                drift = True
                drift_notes.append(
                    f"{family} replication A/A p95 {follow['noise_scale']:.6g} > 2 * discovery {base['noise_scale']:.6g}"
                )
    rows = []
    points = []
    stable_strata = set()
    n_complete = 0
    n_stable = 0
    hard_fail = {"compile_error", "wrong_answer", "runtime_error", "timeout", "infra_error"}
    for quartet in manifest["quartets"]:
        if quartet["split"] == "smoke":
            continue
        qid = quartet["quartet_id"]
        family = quartet["family"]
        delta = threshold["families"].get(family, {}).get("delta")
        failed_cells = []
        missing = False
        for session_name in ("discovery", repl_session):
            for c in (0, 1):
                for e in (0, 1):
                    attempt = attempts[session_name].get((qid, c, e))
                    note = skipped.get((session_name, qid, c, e))
                    if attempt is None and note is None:
                        missing = True
                        failed_cells.append(f"{session_name}:c{c}e{e}:absent")
                    elif attempt is None:
                        missing = True
                        failed_cells.append(f"{session_name}:c{c}e{e}:{note['detail']}")
                    elif attempt["status"] in hard_fail:
                        failed_cells.append(f"{session_name}:c{c}e{e}:{attempt['status']}")
        d_blocks = discovery.get(qid, [])
        r_blocks = replication.get(qid, [])
        d_complete = len(d_blocks) == BLOCKS_PER_SESSION
        r_complete = len(r_blocks) == BLOCKS_PER_SESSION
        pattern_d = pattern_r = None
        summary = {"d0": None, "d1": None, "I": None}
        repl_summary = {"d0": None, "d1": None, "I": None}
        if d_complete and delta is not None:
            summary = {
                "d0": median([item["d0"] for item in d_blocks]),
                "d1": median([item["d1"] for item in d_blocks]),
                "I": median([item["I"] for item in d_blocks]),
            }
            pattern_d = session_pattern(summary["d0"], summary["d1"], delta)
        if r_complete and delta is not None:
            repl_summary = {
                "d0": median([item["d0"] for item in r_blocks]),
                "d1": median([item["d1"] for item in r_blocks]),
                "I": median([item["I"] for item in r_blocks]),
            }
            pattern_r = session_pattern(repl_summary["d0"], repl_summary["d1"], delta)
        both = d_complete and r_complete
        if both:
            n_complete += 1
        label = classify_quartet(pattern_d, pattern_r, failed=bool(failed_cells), missing=not both or missing)
        if label == "stable_reversal":
            n_stable += 1
            stable_strata.add((family, quartet["m_band"]))
        if both:
            for session_name, blocks in (("discovery", d_blocks), (repl_session, r_blocks)):
                for item in blocks:
                    points.append({"family": family, "session": session_name, "quartet_id": qid, **item})
        rows.append({
            "quartet_id": qid,
            "family": family,
            "split": quartet["split"],
            "M": quartet["M"],
            "m_band": quartet["m_band"],
            "shape": "x".join(str(v) for v in quartet["shape"]),
            "discovery_blocks": len(d_blocks),
            "replication_blocks": len(r_blocks),
            "discovery_d0": summary["d0"],
            "discovery_d1": summary["d1"],
            "discovery_I": summary["I"],
            "replication_d0": repl_summary["d0"],
            "replication_d1": repl_summary["d1"],
            "replication_I": repl_summary["I"],
            "delta": delta,
            "pattern_discovery": pattern_d,
            "pattern_replication": pattern_r,
            "classification": label,
            "failed_cells": ";".join(failed_cells),
            "discovery_interval": bootstrap_interval(d_blocks, PLAN_SEED) if d_complete else None,
            "replication_interval": bootstrap_interval(r_blocks, PLAN_SEED) if r_complete else None,
        })
    decision = decide(21, n_complete, stable_strata, n_stable, drift)
    write_table(run, rows)
    write_plot(run, points, rows, threshold)
    write_decision(run, manifest, rows, decision, n_complete, n_stable, stable_strata, drift_notes, threshold, repl_session)
    print(f"decision {decision} complete {n_complete}/21 stable {n_stable}", flush=True)


def write_table(run: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "quartet_id", "family", "split", "M", "m_band", "shape",
        "discovery_blocks", "replication_blocks",
        "discovery_d0", "discovery_d1", "discovery_I",
        "replication_d0", "replication_d1", "replication_I",
        "delta", "pattern_discovery", "pattern_replication", "classification", "failed_cells",
    ]
    lines = [",".join(columns)]
    for row in rows:
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append("" if value is None else str(value))
        lines.append(",".join(values))
    (run / "quartets.csv").write_text("\n".join(lines) + "\n")


def write_plot(run: Path, points: list[dict[str, Any]], rows: list[dict[str, Any]], threshold: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"G": "#1f77b4", "R": "#ff7f0e"}
    markers = {"discovery": "o", "replication": "s", "replication_rerun": "D"}
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    for family in ("G", "R"):
        delta = threshold["families"].get(family, {}).get("delta")
        if delta is None:
            continue
        ax.axvline(delta, color=colors[family], ls=":", lw=0.8)
        ax.axvline(-delta, color=colors[family], ls=":", lw=0.8)
        ax.axhline(delta, color=colors[family], ls="--", lw=0.8)
        ax.axhline(-delta, color=colors[family], ls="--", lw=0.8)
    for point in points:
        ax.scatter(point["d0"], point["d1"], s=16, alpha=0.35, color=colors[point["family"]], marker=markers.get(point["session"], "o"))
    for row in rows:
        for session_name, d0_key, d1_key, interval_key in (
            ("discovery", "discovery_d0", "discovery_d1", "discovery_interval"),
            ("replication", "replication_d0", "replication_d1", "replication_interval"),
        ):
            if row[d0_key] is None:
                continue
            interval = row[interval_key] or {}
            xerr = yerr = None
            if interval:
                d0_lo, d0_hi = interval["d0"]
                d1_lo, d1_hi = interval["d1"]
                xerr = [[max(0.0, row[d0_key] - d0_lo)], [max(0.0, d0_hi - row[d0_key])]]
                yerr = [[max(0.0, row[d1_key] - d1_lo)], [max(0.0, d1_hi - row[d1_key])]]
            ax.errorbar(
                row[d0_key], row[d1_key], xerr=xerr, yerr=yerr,
                fmt=markers.get(session_name, "o"), color=colors[row["family"]], ms=7, lw=0.8,
            )
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("d0 = log(T00 / T01)")
    ax.set_ylabel("d1 = log(T10 / T11)")
    ax.set_title("21 shapes, 12 blocks per session (3 cycles)")
    ax.scatter([], [], color=colors["G"], label="G")
    ax.scatter([], [], color=colors["R"], label="R")
    ax.scatter([], [], color="black", marker="o", label="discovery median")
    ax.scatter([], [], color="black", marker="s", label="replication median")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "reversals.png", dpi=140)
    plt.close(fig)


def write_decision(run, manifest, rows, decision, n_complete, n_stable, strata, drift_notes, threshold, repl_session) -> None:
    card = device_seconds(run, {"smoke", "discovery", "replication", "replication_rerun"})
    failed = [row for row in rows if row["failed_cells"]]
    lines = [
        "# P1 decision",
        "",
        "- stage: P1",
        f"- run_id: `{run.name}`",
        f"- manifest_hash: `{manifest['manifest_hash']}`",
        f"- plan_seed: {manifest['plan_seed']}",
        "- planned: 21 quartets, 84 cells, 2 sessions, 12 blocks",
        f"- completed four-cell quartets in both sessions: {n_complete}/21",
        f"- failed or incomplete rows: {len(failed)}",
        f"- card_seconds: {card:.1f}",
        "- tokens: 0",
        f"- stable_reversal/planned: {n_stable}/21",
        f"- stable_reversal/complete: {n_stable}/{n_complete if n_complete else 0}",
        f"- stable strata: {sorted(strata)}",
        f"- decision: **{decision}**",
        f"- replication session used: `{repl_session}`",
        f"- threshold: `{json.dumps(threshold['families'], sort_keys=True)}`",
        f"- drift: {drift_notes or 'none'}",
        "- raw: `attempts.jsonl`, `blocks.jsonl`, `block_store/`, `costs.jsonl`, `threshold.json`, `quartets.csv`, `reversals.png`",
        "",
        "Positive d0 or d1 means the edit was faster in that context. A stable reversal requires both sessions to clear delta in opposite directions and to agree which context favors the edit.",
        "",
        "| quartet | family | M band | discovery d0 | discovery d1 | replication d0 | replication d1 | class |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        def fmt(value):
            return "" if value is None else f"{value:.4f}"
        lines.append(
            f"| {row['quartet_id']} | {row['family']} | {row['m_band']} | {fmt(row['discovery_d0'])} | {fmt(row['discovery_d1'])} | {fmt(row['replication_d0'])} | {fmt(row['replication_d1'])} | {row['classification']} |"
        )
    if failed:
        lines.extend(["", "## Failures", ""])
        for row in failed:
            lines.append(f"- {row['quartet_id']}: {row['failed_cells']}")
    lines.extend([
        "",
        "## Acceptance",
        "",
        f"- planned cells: {21 * 4}",
        f"- rows in the rebuilt table: {len(rows)}",
        "- timings in `blocks.jsonl` are written only for finite positive device samples",
        "- no training output and no test-label fields are part of this run",
        "",
    ])
    if decision == "go":
        lines.append("Next: P2's grouped manifest is not implemented yet. Do not start training on this file alone.")
    elif decision == "stop":
        lines.append("Next: stop the reversal main line. A continuous-interaction summary is in the d0/d1 columns.")
    else:
        lines.append("Next: do not start P2. Coverage or measurement drift is unresolved.")
    (run / "decision.md").write_text("\n".join(lines) + "\n")


def acceptance_problems(run: Path) -> list[str]:
    problems = []
    root = run / "block_store"
    if not root.exists():
        return ["block_store is missing"]
    for path in root.glob("*/*.json"):
        payload = json.loads(path.read_text())
        if not payload.get("complete_ab"):
            continue
        labels = [sample["graph_id"] for sample in payload["samples"] if sample["control_kind"] == "ab"]
        if sorted(labels) != sorted(AB_LABELS):
            problems.append(f"{path.name} does not contain each cell once")
        for sample in payload["samples"]:
            value = sample["device_us"]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                problems.append(f"{path.name} has a non-positive sample")
    return problems
