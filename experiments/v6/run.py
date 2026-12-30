"""V6 experiment driver. No trainer, weight updates or local execution of generated code."""
import argparse
import importlib.util
import json
import math
import os
import platform
import re
import secrets
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .protocol import MODEL, ROOT, SPECS, canonical, check_cpu, digest, points, prompt, reference, schedule
from .report import summarize

CLIENT = ROOT / "uni_agent/tasks/triton_op_generator/kernelgym_client.py"
SPEC = importlib.util.spec_from_file_location("v6_kernelgym", CLIENT)
KG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(KG)
EXPERIMENT = Path(__file__).parent
MAX_OUTPUT = 4096
MAX_CONTEXT = 26112


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(canonical(data) + "\n", encoding="utf-8")
    temp.replace(path)


def binding():
    policy = os.getenv("V6_POLICY_URL", "http://127.0.0.1:8000/v1").rstrip("/").removesuffix("/v1")
    gym = os.getenv("KERNELGYM_SERVER_URL", "http://10.1.30.41:19001").rstrip("/")
    for url in (policy, gym):
        loc = urlsplit(url)
        if loc.scheme not in ("http", "https") or not loc.hostname or loc.username or loc.query or loc.fragment:
            raise ValueError("Use a service URL without credentials or query parameters")
    return policy, gym


def frozen():
    return {
        "revision": "v6.1", "max_output_tokens": MAX_OUTPUT, "max_context_tokens": MAX_CONTEXT,
        "model": MODEL, "jobs": schedule(), "services_sha": digest(canonical(binding())),
        "public_sha": {op: digest(reference(op)) for op in SPECS},
        "sources": {f.name: digest(f.read_text(encoding="utf-8"))
                    for f in [CLIENT, *(EXPERIMENT / n for n in ("run.py", "protocol.py", "report.py"))]},
        "correctness_trials": 3, "performance_trials": 10, "max_turns": 12, "repairs": 1,
    }


def prepare(run):
    if run.exists():
        raise FileExistsError("Use a new experiment directory")
    seed = secrets.token_hex(24)
    contract = {op: points(op, seed) for op in SPECS}
    check_cpu(contract)
    meta = frozen()
    meta["holdout_sha"] = digest(canonical(contract))
    meta["created"] = time.time()
    meta["python"] = platform.python_version()
    meta["cpu_reference_checks"] = len(contract) * 12
    run.mkdir(parents=True, mode=0o700)
    write(run / "private/inputs.json", contract)
    write(run / "return/manifest.json", meta)
    print("READY: 12 references, 96 generation jobs. No policy or evaluator requests.")


def verify(run):
    meta = read(run / "return/manifest.json")
    if any(meta[k] != v for k, v in frozen().items()):
        raise ValueError("Manifest mismatch: code, endpoints, public data or jobs changed")
    contract = read(run / "private/inputs.json")
    if digest(canonical(contract)) != meta["holdout_sha"]:
        raise ValueError("Holdout changed")
    return contract


def check_services(run):
    policy, gym = binding()
    key = os.getenv("MODEL_API_KEY", "EMPTY")
    request = Request(policy + "/v1/models", headers={"Authorization": "Bearer " + key})
    with urlopen(request, timeout=15) as r:
        models = json.load(r)["data"]
    if MODEL not in [x["id"] for x in models]:
        raise RuntimeError("Expected frozen Qwen3.8-27B on the policy endpoint")
    with urlopen(gym + "/", timeout=15) as r:
        if r.status != 200:
            raise RuntimeError("KernelGYM unavailable")
    version = subprocess.check_output(["claude", "--version"], timeout=20, text=True).strip()
    current = {"cli": version, "model": MODEL, "service": digest(canonical(binding()))}
    path = run / "return/services.json"
    if path.exists() and read(path) != current:
        raise RuntimeError("CLI or service changed")
    write(path, current)


def output_exhausted(data, result):
    """A server rejection or exhausted trajectory is not a completed short response."""
    error = data.get("error") or {}
    if not isinstance(error, dict):
        error = {"message": str(error)}
    flags = {str(x).lower() for x in (data.get("subtype"), data.get("stop_reason"),
                                      error.get("type"), error.get("code"), data.get("api_error_status"))}
    failed = result.returncode or data.get("is_error") or error
    message = " ".join(str(s) for s in (data.get("result"), error.get("message"), result.stderr)).lower()
    if failed and (flags & {"invalid_request_error", "authentication_error", "rate_limit_error"}
                   or data.get("api_error_status") or re.search(r"\b(?:api error:|http)\s*[45]\d\d\b", message)
                   or any(hint in message for hint in ("trajectory limit", "trajectory capacity", "prompt_length",
                                                      "context length", "context window", "context_length",
                                                      "prompt is too long", "prompt too long", "invalid_request",
                                                      "invalid request", "unauthorized", "connection refused"))):
        raise RuntimeError(f"Claude service/context rejection (exit={result.returncode}). Check backend logs.")
    if flags & {"max_output_tokens", "error_max_output_tokens", "max_tokens"}:
        return True
    return bool(failed and re.search(
        r"\bmax_output_tokens\b|output token maximum|output token limit|response exceeded .{0,30}output tokens",
        message,
    ))


def generate(folder, text):
    """Single fresh Claude Code session. Only the public input is available for feedback."""
    policy, _ = binding()
    env = dict(os.environ)
    env.update(ANTHROPIC_BASE_URL=policy, ANTHROPIC_MODEL=MODEL,
               ANTHROPIC_AUTH_TOKEN=os.getenv("MODEL_API_KEY", "EMPTY"),
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="1",
               CLAUDE_CODE_MAX_CONTEXT_TOKENS=str(MAX_CONTEXT), CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(MAX_OUTPUT),
               CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT="1", CLAUDE_CODE_MAX_RETRIES="0", IS_SANDBOX="1",
               CLAUDE_CODE_DISABLE_BACKGROUND_TASKS="1")
    env.pop("ANTHROPIC_API_KEY", None)
    cmd = ["claude", "-p", text, "--model", MODEL, "--permission-mode", "dontAsk",
           "--tools", "Read,Write", "--allowedTools", "Read,Write", "--disable-slash-commands",
           "--effort", "xhigh", "--max-turns", "12", "--output-format", "json", "--system-prompt",
           "Implement the operator in the current working directory. Only use Read and Write. "
           "Do not read skills, history or other directories. Stop after writing the implementation."]
    start = time.monotonic()
    result = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, text=True, timeout=3600)
    try:
        data = json.loads(result.stdout)
    except ValueError:
        data = {"result": result.stdout}
        if not result.returncode or not output_exhausted(data, result):
            raise RuntimeError(f"Claude CLI exit {result.returncode}, no JSON result. Check the endpoint.") from None
    turn_limit = data.get("subtype") == "error_max_turns"
    output_limit = output_exhausted(data, result)
    if (result.returncode or data.get("is_error") or data.get("error")) and not (turn_limit or output_limit):
        raise RuntimeError(f"Unclassified Claude session error (exit={result.returncode}); check backend logs.")
    usage = data.get("usage") or {}
    tokens = {k: usage.get(k) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                        "cache_creation_input_tokens")}
    return {"wall_s": time.monotonic() - start, "usage": tokens, "turns": data.get("num_turns"),
            "prompt_sha": digest(text), "turn_limit": turn_limit, "output_limit": output_limit,
            "exit_code": result.returncode, "max_output_tokens": MAX_OUTPUT}


def classify(raw):
    if str(raw.get("status")).lower() != "completed":
        return "unknown"
    if any(s in str(raw.get("error_code")).upper() for s in ("TIMEOUT", "INFRA", "NETWORK", "SERVER", "WORKER")):
        return "unknown"
    if raw.get("decoy_kernel") is True:
        return "fail"
    if raw.get("compiled") is False or raw.get("correctness") is False:
        return "fail"
    if raw.get("compiled") is not True or raw.get("correctness") is not True:
        return "unknown"
    case = (raw.get("metadata") or {}).get("case_summary") or {}
    if isinstance(case, dict) and case.get("failed_cases") not in (None, 0, "0"):
        return "fail"
    return "pass"


def evaluate(src, code):
    _, gym = binding()
    start = time.monotonic()
    task = "v6-" + uuid.uuid4().hex
    raw = KG.evaluate(url=gym, task_id=task, reference_code=src, kernel_code=code,
                      entry_point="Model", backend="triton", toolkit="sandbox_v3",
                      correctness_trials=3, performance_trials=10, enable_profiling=True,
                      enable_triton_detection=True, timeout=900, poll_interval=2)
    return {**raw, "_request_id": task, "_wall_s": time.monotonic() - start}


def compact(raw):
    keys = ("_request_id", "_wall_s", "compiled", "correctness", "decoy_kernel", "error_code",
            "kernel_runtime", "reference_runtime", "speedup")
    data = {k: raw.get(k) for k in keys}
    for k in ("kernel_runtime", "reference_runtime", "speedup"):
        v = data[k]
        if not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0:
            data[k] = None
    data["label"] = classify(raw)
    return data


CONTROL = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x, y, n, BLOCK: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        off = i * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x + off, mask=off < n, other=0.)
        tl.store(y + off, tl.maximum(v, 0.0), mask=off < n)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        relu_kernel[(256,)](x, y, x.numel(), BLOCK=1024)
        return y
"""


def controls(run, phase):
    path = run / "return" / f"{phase}_controls.json"
    if path.exists():
        return
    src = reference("relu", {"size": 3079, "seed": 918})
    good = compact(evaluate(src, CONTROL))
    bad = compact(evaluate(src, CONTROL.replace("tl.maximum(v, 0.0)", "v + 1.0")))
    if (good["label"] != "pass" or bad["label"] != "fail" or bad["compiled"] is not True
            or bad["correctness"] is not False or bad["decoy_kernel"]):
        write(run / "return" / f"{phase}_control_error.json", [good, bad])
        raise RuntimeError("KernelGYM controls failed")
    write(path, [good, bad])


def collect(run, job):
    base = run / "private" / job["id"]
    result = base / "generation.json"
    if result.exists():
        return read(result)
    base.mkdir(parents=True, exist_ok=True)
    src = reference(job["op"])
    text = prompt(job["op"], job["arm"])
    attempts = []
    chosen = None
    for index in range(2):
        stage = base / str(index)
        stage.mkdir(exist_ok=True)
        code_file = stage / "kernel.py"
        info = stage / "session.json"
        if not info.exists():
            with tempfile.TemporaryDirectory(prefix="v6-work-") as work:
                folder = Path(work)
                (folder / "reference.py").write_text(src, encoding="utf-8")
                if chosen:
                    (folder / "kernel_code.py").write_text(chosen, encoding="utf-8")
                response = generate(folder, text)
                output = folder / "kernel_code.py"
                if output.is_symlink():
                    raise RuntimeError("Invalid candidate path")
                candidate = output.read_text(encoding="utf-8") if output.is_file() else ""
                if candidate.strip():
                    code_file.write_text(candidate, encoding="utf-8")
                response["code_sha"] = digest(candidate) if candidate.strip() else None
                write(info, response)
        meta = read(info)
        attempts.append(meta)
        if not meta["code_sha"]:
            break
        chosen = code_file.read_text(encoding="utf-8")
        if digest(chosen) != meta["code_sha"] or digest(text) != meta["prompt_sha"]:
            raise ValueError("Session data changed")
        fp = stage / "public.json"
        if not fp.exists():
            raw = evaluate(src, chosen)
            if classify(raw) == "unknown":
                write(stage / "incident.json", raw)
                raise RuntimeError("Public evaluator unavailable. Resume the same run after service recovery.")
            write(fp, raw)
        raw = read(fp)
        meta["public"] = compact(raw)
        if classify(raw) == "pass":
            break
        feedback = KG.summarize_error(str(raw.get("error_message") or ""))[:700]
        text += ("\nThe public example failed. Read kernel_code.py and rewrite it once. "
                 f"compiled={raw.get('compiled')}, decoy={raw.get('decoy_kernel')}, error={feedback}")
    verdict = next((a["public"] for a in reversed(attempts) if "public" in a), None)
    record = {**job, "attempts": attempts, "code_sha": digest(chosen) if chosen else None,
              "public": verdict["label"] if verdict else "no_output"}
    if chosen:
        (base / "final.py").write_text(chosen, encoding="utf-8")
    write(result, record)
    return record


def measure(run, record, point):
    base = run / "private" / record["id"]
    code = (base / "final.py").read_text(encoding="utf-8")
    if digest(code) != record["code_sha"]:
        raise ValueError("Frozen candidate changed")
    calls = []
    for session in ("a", "b"):
        path = base / f"{point['point']}_{session}.json"
        if not path.exists():
            raw = evaluate(reference(record["op"], point), code)
            write(path, raw)
        calls.append(compact(read(path)))
        if calls[0]["label"] == "pass":
            break
    labels = {x["label"] for x in calls}
    if len(calls) == 2 and calls[0]["compiled"] != calls[1]["compiled"]:
        labels.add("unknown")
    label = calls[0]["label"] if len(labels) == 1 else "unknown"
    return {"point": point["point"], "label": label, "calls": calls}


def run_stage(run, action, limit):
    contract = verify(run)
    jobs = schedule()
    start = time.monotonic()
    if action in ("smoke", "generate"):
        if (run / "return/freeze.json").exists():
            raise RuntimeError("Already frozen. Use evaluate.")
        if action == "smoke" and (run / "return/smoke.json").exists():
            print("Smoke already complete")
            return
        check_services(run)
        if action == "generate" and not (run / "return/smoke.json").exists():
            raise RuntimeError("Run the two-session smoke first")
        controls(run, "smoke")
        records = []
        generation = run / "return/generation.json"
        saved = len(read(generation)) if generation.exists() else 0
        for job in jobs[:2] if action == "smoke" else jobs:
            if time.monotonic() - start > limit:
                raise TimeoutError("Stage limit. Resume with the same run directory.")
            row = collect(run, job)
            records.append(row)
            if len(records) > saved:
                write(generation, records)
            print(job["id"], row["public"], flush=True)
            if any(a.get("output_limit") for a in row["attempts"]):
                print(job["id"], "output_limit", MAX_OUTPUT, "file_present", bool(row["code_sha"]), flush=True)
            if len(records) >= 4 and all(not r["code_sha"] for r in records[-4:]):
                raise RuntimeError("Four consecutive missing outputs. Preserve run for diagnosis.")
        if action == "smoke":
            if not all(r["code_sha"] for r in records) or not any(r["public"] == "pass" for r in records):
                raise RuntimeError("Smoke failed: check output and evaluator. No substitution.")
            write(run / "return/smoke.json", {"ok": True, "included_in_main": True})
        else:
            write(run / "return/freeze.json", {"sha": digest(canonical(records)), "n": len(records)})
        return
    records = [read(run / "private" / j["id"] / "generation.json") for j in jobs]
    if read(run / "return/freeze.json") != {"sha": digest(canonical(records)), "n": len(jobs)}:
        raise ValueError("Generation must complete and freeze before evaluation")
    controls(run, "evaluate")
    output = []
    completed = run / "return/outcomes.json"
    saved = len(read(completed)) if completed.exists() else 0
    for row in records:
        tests = []
        if row["public"] == "pass":
            for point in contract[row["op"]]:
                if time.monotonic() - start > limit:
                    raise TimeoutError("Stage limit. Resume with the same run directory.")
                tests.append(measure(run, row, point))
        output.append({**row, "tests": tests})
        if len(output) > saved or len(output) == len(records):
            write(completed, output)
        print(row["id"], len(tests), flush=True)
    write(run / "return/summary.json", summarize(output))
    print("DONE", run / "return")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "generate", "evaluate"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=24)
    args = parser.parse_args()
    run = args.run.resolve()
    if ROOT == run or ROOT in run.parents or not 0 < args.hours <= 96:
        parser.error("Use a private path outside the repository and a positive limit up to 96 hours")
    os.umask(0o077)
    if args.stage == "prepare":
        prepare(run)
    else:
        # Prevent a second driver from duplicating generation or measurements.
        import fcntl
        with (run / "driver.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_stage(run, args.stage, args.hours * 3600)


if __name__ == "__main__":
    main()
