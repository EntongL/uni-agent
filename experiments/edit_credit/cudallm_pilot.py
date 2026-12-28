"""How many kernels that RL already judged correct break on another legal shape?

Correctness only. No generation, no training, no timing. Historical prompts never
asked for dynamic shapes, so a failure means "the single-shape reward did not
ensure generalization", not "the model broke the task contract".

    python3 -m experiments.edit_credit.cudallm_pilot

One command does everything: pick 120 tasks, build legal shapes on CPU, check 5
controls with known outcomes on the card, then measure the tasks. It stops if a
control is wrong. Run it again to resume.

Kernels, references and raw results stay in the pilot directory outside the
repository. Only ``pilot/<pilot directory name>.json`` is written here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from experiments.edit_credit.cudallm_points import POINTS, SHAPE_POINTS
from experiments.edit_credit.io_util import (
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
    write_jsonl,
)
from experiments.edit_credit.measure_edits import BENCH, launch_isolated
from experiments.edit_credit.q3_source_check import EVAL_POOLS, load_eval_names, overlap_report, wilson_interval
from experiments.edit_credit.reconstruct_versions import (
    CODE_STORE,
    EPISODE_RE,
    PROD_ROOT,
    TOKENIZER_DIR,
    TokenizerHolder,
    episode_from_text,
    family_of,
    iter_sessions,
    load_attempt,
    op_from_episode,
)
from experiments.edit_credit.score_edits import CRASH, FAIL, PASS

EDIT = Path(__file__).resolve().parent
V4_RUNS = Path("/mnt/model/lientong/v4_runs")
DEFAULT_RUN = PROD_ROOT / "qwen38-27b-cudallm-formal-h2"
SEED = 20261225
QUOTA = {"elementwise": 45, "softmax": 16, "norm": 16, "reduce": 16, "gemm": 16, "loss": 11}
HOLDOUT_FAMILIES = {"conv", "interpolate", "pool"}
MIN_DECIDABLE = 90
# Fixed before any result exists.
THRESHOLDS = {"option_b": 0.10, "option_c": 0.05}
CONTRACT_TIMEOUT_S = 180
FAILS = (FAIL, CRASH)

# Outcomes already known from V4.5 Z and B1, on shapes measured there.
CONTROLS = (
    ("square-1", "level2/1_Square_matrix_multiplication_.py", "0ebeb971bba393da931fc62ec24fd4281f9a6b8255c9004e40e942147fbe1ede", "[torch.randn(128, 128), torch.randn(128, 128)]", "fail"),
    ("square-2", "level2/1_Square_matrix_multiplication_.py", "40cfd35f965c88a586df22994ac190a47e6a37fe2ed0b7e37c985b7838cbcda3", "[torch.randn(128, 128), torch.randn(128, 128)]", "fail"),
    ("logsoftmax-bad", "level1/9_LogSoftmax.py", "f22c7ce6c04d63759ac5168b7bd32809ac3a88f0d0579ffedcf77f597e69dee3", "[torch.randn(64, 512)]", "fail"),
    ("logsoftmax-good", "level1/9_LogSoftmax.py", "e36ef6f8ba6502fe74e3da4b40838e5ea21395ed88c8131ea06a8c708c4b5e0a", "[torch.randn(64, 512)]", "pass"),
    ("tanh-good", "level1/5_Tanh.py", "3eb5257550833b1a7cc14209ec49fcaf455a0adcac1aaeba430d0d11d1198b24", "[torch.randn(256, 4096)]", "pass"),
)


# --- sampling -----------------------------------------------------------------


def session_episode(session_dir: Path, tokenizer) -> str | None:
    """Logs usually name the episode. Decode token ids only when they do not."""
    names = set()
    for log in ("task.log", "framework.log"):
        path = session_dir / log
        if path.is_file():
            names.update(EPISODE_RE.findall(path.read_text(encoding="utf-8", errors="replace")))
    names = {name for name in names if re.search(r"-[0-9a-f]{32}$", name)}  # agents also log "/episodes/..."
    if len(names) == 1:
        return names.pop()
    npz = session_dir / "trajectory.npz"
    return episode_from_text(tokenizer().decode_npz(npz)) if npz.is_file() else None


def find_episode(run_dir: Path, episode_id: str | None) -> Path | None:
    """Newer runs give each agent its own sandbox and nest the episode inside it."""
    if not episode_id:
        return None
    flat = run_dir / "episodes" / episode_id
    if flat.is_dir():
        return flat
    return nested_episodes(run_dir).get(episode_id)


@lru_cache(maxsize=None)
def nested_episodes(run_dir: Path) -> dict[str, Path]:
    return {path.name: path for path in (run_dir / "episodes").glob("*/episodes/*")}


def collect(run_dir: Path, steps: set[int], tokenizer) -> tuple[list[dict], Counter]:
    """Final submissions that production judged correct and not a decoy."""
    rows, dropped, seen = [], Counter(), set()
    for step, session_dir in iter_sessions(run_dir):
        if step not in steps:
            continue
        episode_id = session_episode(session_dir, tokenizer)
        episode = find_episode(run_dir, episode_id)
        if episode is None:
            dropped["episode_missing"] += 1
            continue
        if episode_id in seen:
            dropped["duplicate_episode"] += 1
            continue
        seen.add(episode_id)
        kernel, reference = episode / "output/kernel_code.py", episode / "reference.py"
        verdict = load_attempt(episode / "final-eval/result.json")
        if verdict is None or not kernel.is_file() or not reference.is_file():
            dropped["no_final_result"] += 1
            continue
        if verdict["correctness"] is not True or verdict["decoy_kernel"] is True:
            dropped["not_passed"] += 1
            continue
        op_id = op_from_episode(episode_id)
        rows.append({
            "step": step,
            "session": session_dir.name,
            "episode_id": episode_id,
            "op_id": op_id,
            "family": family_of(op_id),
            "kernel": str(kernel),
            "reference": str(reference),
            "child_hash": sha256_file(kernel),
            "reference_hash": sha256_file(reference),
        })
    return rows, dropped


def bare_name(op_id: str) -> str:
    """Drop dataset row ids: ``01810_GELU_1052`` and ``GELU_1052`` are both GELU."""
    return re.sub(r"^\d{5}_|_\d+$", "", op_id.split("/")[-1])


def drop_eval_overlap(rows: list[dict]) -> tuple[list[dict], list[str]]:
    names = load_eval_names()
    assert set(names) == EVAL_POOLS
    kept, removed = [], set()
    for row in rows:
        hit = overlap_report(bare_name(row["op_id"]), names, HOLDOUT_FAMILIES)
        if hit["exact_eval"] or hit["holdout_family"] or hit["observation"]:
            removed.add(row["op_id"])
        else:
            kept.append(row)
    return kept, sorted(removed)


def sampling_order(rows: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """One random session per task, tasks shuffled inside each family."""
    rng = random.Random(seed)
    by_op = defaultdict(list)
    for row in rows:
        by_op[row["op_id"]].append(row)
    order = defaultdict(list)
    for op_id in sorted(by_op):
        pick = rng.choice(sorted(by_op[op_id], key=lambda row: row["episode_id"]))
        order[pick["family"] if pick["family"] in QUOTA else "elementwise"].append(pick)
    for family in sorted(order):
        rng.shuffle(order[family])
    return dict(order)


def make_contract(reference: Path, out: Path) -> dict:
    """Each reference runs in its own process; some hang or crash on odd shapes."""
    if not out.is_file():
        command = [sys.executable, "-B", "-m", "experiments.edit_credit.cudallm_points", str(reference), str(out)]
        env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "OMP_NUM_THREADS": "4"}
        try:
            proc = subprocess.run(
                command, cwd=EDIT.parents[1], env=env, capture_output=True, text=True, timeout=CONTRACT_TIMEOUT_S
            )
            if not out.is_file():
                write_json(out, {"ok": False, "reason": "contract_crashed", "error": (proc.stderr or "")[-500:]})
        except subprocess.TimeoutExpired:
            write_json(out, {"ok": False, "reason": "contract_timeout"})
    return read_json(out)


def fill_quota(order: dict[str, list[dict]], quota: dict[str, int], contract_of, workers: int = 8):
    """Walk each family in frozen order until its quota of usable tasks is met."""
    accepted, examined = [], []
    position = {family: 0 for family in order}

    def advance(family: str, need: int) -> int:
        while need > 0 and position[family] < len(order[family]):
            batch = order[family][position[family]: position[family] + need]
            position[family] += len(batch)
            with ThreadPoolExecutor(workers) as pool:
                contracts = list(pool.map(contract_of, batch))
            for row, contract in zip(batch, contracts):
                examined.append({"op_id": row["op_id"], "family": family, "ok": contract["ok"], "reason": contract.get("reason")})
                if contract["ok"]:
                    accepted.append({**row, "family": family, "contract": contract})
                    need -= 1
        return need

    missing = sum(advance(family, count) if family in order else count for family, count in quota.items())
    if missing and "elementwise" in order:
        advance("elementwise", missing)
    return accepted, examined


def make_job(row: dict, contract: dict, pilot: Path, arm: str) -> dict:
    code, reference = pilot / "code" / f"{row['child_hash']}.py", pilot / "refs" / f"{row['reference_hash']}.py"
    for source, target in ((row["kernel"], code), (row["reference"], reference)):
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            shutil.copyfile(source, target)
    return {
        "job_id": f"{arm}-{sha256_text(row['op_id'])[:12]}-{row['child_hash'][:8]}",
        "arm": arm,
        "step": row.get("step"),
        "episode_id": row.get("episode_id"),
        "op_id": row["op_id"],
        "family": row["family"],
        "child_hash": row["child_hash"],
        "child_code": str(code),
        "reference_path": str(reference),
        "modes": contract["modes"],
        "axis": {key: contract[key] for key in ("size", "move", "breaks_equality")},
        "points": contract["points"],
    }


def control_jobs(pilot: Path) -> list[dict]:
    jobs = []
    for name, op_id, digest, inputs, expected in CONTROLS:
        source = (BENCH / op_id).read_text(encoding="utf-8")
        reference = pilot / "controls" / f"{name}.py"
        reference.parent.mkdir(parents=True, exist_ok=True)
        reference.write_text(f"{source}\n\nimport torch\n\n\ndef get_inputs():\n    return {inputs}\n", encoding="utf-8")
        contract = make_contract(reference, pilot / "contracts" / f"control-{name}.json")
        if not contract["ok"]:
            raise SystemExit(f"control {name} has no contract: {contract}")
        if sha256_file(CODE_STORE / f"{digest}.py") != digest:
            raise SystemExit(f"control {name} no longer matches its recorded hash")
        row = {
            "op_id": op_id, "family": family_of(op_id), "kernel": str(CODE_STORE / f"{digest}.py"),
            "reference": str(reference), "child_hash": digest, "reference_hash": sha256_file(reference),
        }
        jobs.append({**make_job(row, contract, pilot, "control"), "job_id": f"control-{name}", "expected": expected})
    return jobs


def prepare(run_dir: Path, steps: set[int], compare_steps: set[int], pilot: Path) -> dict:
    if (pilot / "frozen.json").exists():
        raise SystemExit(f"{pilot} is already frozen; use a new directory")
    tokenizer = lru_cache(lambda: TokenizerHolder(TOKENIZER_DIR))

    rows, dropped = collect(run_dir, steps, tokenizer)
    print(f"{len(rows)} passing submissions in steps {sorted(steps)}; dropped {dict(dropped)}", flush=True)
    kept, overlap = drop_eval_overlap(rows)
    order = sampling_order(kept)
    if not order:
        raise SystemExit("no usable submission; check --run-dir and --steps")

    def contract_of(row: dict) -> dict:
        return make_contract(Path(row["reference"]), pilot / "contracts" / f"{row['reference_hash']}.json")

    accepted, examined = fill_quota(order, QUOTA, contract_of)
    jobs = [make_job(row, row["contract"], pilot, "main") for row in accepted]
    if compare_steps:
        contracts = {(row["op_id"], row["reference_hash"]): row for row in accepted}
        others, _ = collect(run_dir, compare_steps, tokenizer)
        others = [row for row in others if (row["op_id"], row["reference_hash"]) in contracts]
        for picks in sampling_order(others).values():
            for pick in picks:
                main = contracts.get((pick["op_id"], pick["reference_hash"]))
                jobs.append(make_job({**pick, "family": main["family"]}, main["contract"], pilot, "compare"))
    jobs = control_jobs(pilot) + jobs
    write_jsonl(pilot / "jobs.jsonl", jobs)
    checked = Counter(row["family"] for row in examined)
    usable = Counter(row["family"] for row in examined if row["ok"])
    frozen = {
        "created_utc": utc_now(),
        "run_dir": str(run_dir),
        "steps": sorted(steps),
        "compare_steps": sorted(compare_steps),
        "seed": SEED,
        "quota": QUOTA,
        "thresholds": THRESHOLDS,
        "min_decidable": MIN_DECIDABLE,
        "dropped_sessions": dict(dropped),
        "eval_overlap_removed": overlap,
        "frame_ops": {family: len(rows) for family, rows in order.items()},
        "accepted": dict(usable),
        "rejected": dict(Counter(row["reason"] for row in examined if not row["ok"])),
        # Estimated number of measurable tasks each family stands for.
        "weights": {family: len(order[family]) * usable[family] / checked[family] for family in checked},
        "examined": examined,
        "jobs_sha256": sha256_file(pilot / "jobs.jsonl"),
        "arms": dict(Counter(job["arm"] for job in jobs)),
    }
    write_json(pilot / "frozen.json", frozen)
    return frozen


# --- measurement --------------------------------------------------------------


def measure(job: dict, session: str, device: str, pilot: Path, backend: str = "npu", mode: str | None = None) -> dict:
    """Session A settles the module mode on s0; session B must reuse it."""
    started = time.perf_counter()
    for candidate in [mode] if mode else job["modes"]:
        record = {
            **job,
            "kind": "version",
            "backend_class": "pilot",
            "device": device,
            "module_mode": candidate,
            "shapes": [point["input_id"] for point in job["points"]],
            "s0": "s0",
        }
        work = pilot / "work" / f"{job['job_id']}.{session}.{candidate}"
        shutil.rmtree(work, ignore_errors=True)  # stale progress would skip shapes
        result = launch_isolated(record, backend_name=backend, work=work)
        result["module_mode"] = candidate
        if (result.get("status") or {}).get("child", {}).get("s0") == PASS:
            break
    result["wall_s"] = time.perf_counter() - started
    return result


def needs_retest(job: dict, result: dict) -> bool:
    child = (result.get("status") or {}).get("child") or {}
    if any(child.get(point) in FAILS for point in POINTS):
        return True
    return int(sha256_text(job["job_id"])[:8], 16) % 10 == 0


def judge(job: dict, a: dict, b: dict | None) -> dict:
    row = {key: job.get(key) for key in ("job_id", "arm", "step", "op_id", "family", "child_hash", "child_code", "axis")}
    row.update(decidable=False, breaks=None, failed_points=[], strict_only=[], module_mode=a.get("module_mode"))
    if "status" not in a or (b is not None and "status" not in b):
        return {**row, "reason": "worker_failed"}
    first = a["status"]["child"]
    row["status"] = first
    row["detail"] = {point: a["detail"]["child"].get(point) for point in POINTS if first.get(point) in FAILS}
    for point in SHAPE_POINTS:
        try:
            row["strict_only"] += [point] if json.loads(a["detail"]["child"][point])["strict"] is False and first[point] == PASS else []
        except (KeyError, TypeError, ValueError):
            pass
    if first.get("s0") != PASS:
        return {**row, "reason": "s0_not_reproduced"}
    if first.get("s0_reseed") != PASS:
        return {**row, "reason": "depends_on_values"}
    failed = [point for point in SHAPE_POINTS if first.get(point) in FAILS]
    if b is not None:
        second = b["status"]["child"]
        again = [point for point in SHAPE_POINTS if second.get(point) in FAILS]
        failed_twice = [point for point in failed if point in again]
        if second.get("s0") != PASS or (not failed_twice and (failed or again)):
            return {**row, "reason": "not_reproducible"}
        failed = failed_twice
    elif failed:
        return {**row, "reason": "retest_pending"}
    if not failed and any(first.get(point) != PASS for point in SHAPE_POINTS):
        return {**row, "reason": "point_unknown"}
    return {**row, "decidable": True, "breaks": bool(failed), "failed_points": failed, "reason": None}


def control_ok(job: dict, result: dict) -> bool:
    child = (result.get("status") or {}).get("child") or {}
    if job["expected"] == "fail":
        return child.get("plus1") in FAILS
    return all(child.get(point) == PASS for point in POINTS)


# --- summary ------------------------------------------------------------------


def weighted_rate(groups: dict[str, list[int]], weights: dict[str, float]) -> float:
    total = sum(weights[family] for family in groups)
    return sum(weights[family] * sum(values) / len(values) for family, values in groups.items()) / total


def decide(rate: float, decidable: int, wanted: int = MIN_DECIDABLE) -> str:
    if decidable < wanted:
        return "INSUFFICIENT"
    if rate >= THRESHOLDS["option_b"]:
        return "OPTION_B"
    return "EXTEND_TO_300" if rate >= THRESHOLDS["option_c"] else "OPTION_C"


def summarize(jobs: list[dict], results: dict[str, dict], frozen: dict) -> dict:
    rows = [judge(job, results[f"{job['job_id']}.A"], results.get(f"{job['job_id']}.B"))
            for job in jobs if job["arm"] != "control" and f"{job['job_id']}.A" in results]
    main = [row for row in rows if row["arm"] == "main"]
    decided = [row for row in main if row["decidable"]]
    broken = [row for row in decided if row["breaks"]]
    groups = defaultdict(list)
    for row in decided:
        groups[row["family"]].append(int(row["breaks"]))
    summary = {
        "created_utc": utc_now(),
        "scope": "cross-shape transfer diagnosis; prompts did not ask for dynamic shapes",
        "run_dir": frozen["run_dir"],
        "steps": frozen["steps"],
        "planned": sum(job["arm"] == "main" for job in jobs),
        "measured": len(main),
        "decidable": len(decided),
        "breaks": len(broken),
        "undecidable_reasons": dict(Counter(row["reason"] for row in main if not row["decidable"])),
        "card_hours": sum(float(result.get("wall_s") or 0) for result in results.values()) / 3600,
    }
    if decided:
        rng = random.Random(SEED)
        weights = frozen["weights"]
        rate = weighted_rate(groups, weights)
        draws = sorted(
            weighted_rate({family: rng.choices(values, k=len(values)) for family, values in groups.items()}, weights)
            for _ in range(5000)
        )
        complete = summary["measured"] == summary["planned"] and not summary["undecidable_reasons"].get("retest_pending")
        summary.update(
            weighted_rate=rate,
            weighted_ci95=[draws[125], draws[4874]],
            raw_rate=len(broken) / len(decided),
            raw_ci95=list(wilson_interval(len(broken), len(decided))),
            by_family={family: {"n": len(values), "breaks": sum(values)} for family, values in sorted(groups.items())},
            caught_by_single_point={
                point: sum(point in row["failed_points"] for row in broken) for point in SHAPE_POINTS
            },
            breaks_with_equality_kept=sum(not row["axis"]["breaks_equality"] for row in broken),
            strict_only_failures=sum(bool(row["strict_only"]) and not row["breaks"] for row in decided),
            decision=decide(rate, len(decided), frozen["min_decidable"]) if complete else "INCOMPLETE",
        )
    late = {row["op_id"]: row for row in decided}
    pairs = [(late[row["op_id"]], row) for row in rows
             if row["arm"] == "compare" and row["decidable"] and row["op_id"] in late]
    if pairs:
        only_main = sum(m["breaks"] and not c["breaks"] for m, c in pairs)
        only_compare = sum(c["breaks"] and not m["breaks"] for m, c in pairs)
        n = only_main + only_compare
        tail = sum(math.comb(n, k) for k in range(min(only_main, only_compare) + 1)) / 2**n
        summary["paired"] = {
            "compare_steps": frozen["compare_steps"],
            "tasks": len(pairs),
            "main_breaks": sum(m["breaks"] for m, _ in pairs),
            "compare_breaks": sum(c["breaks"] for _, c in pairs),
            "only_main_breaks": only_main,
            "only_compare_breaks": only_compare,
            "exact_mcnemar_p": min(1.0, 2 * tail),
        }
    summary["rows"] = rows
    return summary


def run(pilot: Path, device: str, max_hours: float = 8.0) -> dict:
    frozen = read_json(pilot / "frozen.json")
    if sha256_file(pilot / "jobs.jsonl") != frozen["jobs_sha256"]:
        raise SystemExit("jobs.jsonl changed after it was frozen")
    jobs = read_jsonl(pilot / "jobs.jsonl")
    results_dir = pilot / "results"
    results = {path.name[: -len(".json")]: read_json(path) for path in results_dir.glob("*.json")}

    def once(job: dict, session: str, mode: str | None = None) -> dict | None:
        key = f"{job['job_id']}.{session}"
        if key not in results:
            if sum(float(row.get("wall_s") or 0) for row in results.values()) / 3600 >= max_hours:
                return None
            if sha256_file(Path(job["child_code"])) != job["child_hash"]:
                raise SystemExit(f"{job['child_code']} no longer matches its recorded hash")
            results[key] = measure(job, session, device, pilot, mode=mode)
            write_json(results_dir / f"{key}.json", results[key])
            child = (results[key].get("status") or {}).get("child") or {}
            bad = [point for point in POINTS if child.get(point) in FAILS]
            print(f"{key} {job['op_id']} {results[key]['wall_s']:.0f}s "
                  f"{results[key].get('error') or ('fails: ' + ','.join(bad) if bad else 'passes')}", flush=True)
        return results[key]

    for job in [job for job in jobs if job["arm"] == "control"]:
        result = once(job, "A")
        if result is None or not control_ok(job, result):
            raise SystemExit(f"{job['job_id']} did not behave as known ({job['expected']}); fix the harness first")
    for job in [job for arm in ("main", "compare") for job in jobs if job["arm"] == arm]:
        first = once(job, "A")
        if first is None or (needs_retest(job, first) and "status" in first and once(job, "B", first["module_mode"]) is None):
            print(f"card-hour cap {max_hours} reached; stopping", flush=True)
            break
    summary = summarize(jobs, results, frozen)
    write_json(pilot / "summary.json", summary)
    write_json(EDIT / "pilot" / f"{pilot.name}.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--steps", type=int, nargs="+", default=[10])
    parser.add_argument("--compare-steps", type=int, nargs="*", default=[])
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--max-hours", type=float, default=8.0, help="card-hour cap")
    parser.add_argument("--pilot", type=Path, help="output directory; an existing one is resumed")
    parser.add_argument("--extend-from", type=Path, help="read-only original pilot; freeze and measure unseen tasks")
    parser.add_argument("--target-total", type=int, default=300)
    parser.add_argument("--all-eligible", action="store_true", help="measure every CPU-legal task; no 120 quota")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--freeze-policies", action="store_true")
    parser.add_argument("--extra-seed", action="store_true")
    parser.add_argument("--backend", default="npu")
    args = parser.parse_args()
    if args.extend_from or args.all_eligible or args.freeze_policies:
        from experiments.edit_credit.cudallm_followup import main as followup_main

        followup_main()
        return
    steps = "-".join(map(str, sorted(args.steps + args.compare_steps)))
    pilot = args.pilot or V4_RUNS / f"cudallm_pilot_{args.run_dir.name}_step{steps}"
    print(f"pilot directory: {pilot}", flush=True)
    if not (pilot / "frozen.json").exists():
        frozen = prepare(args.run_dir, set(args.steps), set(args.compare_steps), pilot)
        print(json.dumps({key: value for key, value in frozen.items() if key != "examined"}, indent=2, ensure_ascii=False))
    summary = run(pilot, args.device, args.max_hours)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
