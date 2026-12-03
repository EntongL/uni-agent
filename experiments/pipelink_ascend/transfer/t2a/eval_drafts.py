"""Blind-order KernelGYM evaluation of sealed first drafts. Prints status, not source."""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path


def protocol_ok(done):
    return done.get("finish_reason") == "stop" and not done.get("empty") and not done.get("tool_calls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2100)
    args = parser.parse_args()
    requests = json.loads((args.run / "requests.json").read_text(encoding="utf-8"))
    order = list(requests)
    random.Random(args.seed).shuffle(order)
    (args.run / "eval_order.json").write_text(
        json.dumps([item["id"] for item in order], indent=2), encoding="utf-8")
    for item in order:
        job = args.run / item["id"]
        done_path = job / "done.json"
        out = job / "evaluation.json"
        if out.is_file():
            print(f"{item['id']} already", flush=True)
            continue
        if not done_path.is_file():
            print(f"{item['id']} missing", flush=True)
            continue
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if not protocol_ok(done):
            print(f"{item['id']} protocol_failure", flush=True)
            continue
        command = [
            args.python, str(args.client),
            "--url", args.url,
            "--task-id", item["id"],
            "--reference", str(args.refs / f"{item['task']}.py"),
            "--kernel", str(job / "kernel_code.py"),
            "--entry-point", "Model",
            "--backend", "triton",
            "--enable-triton-detection",
            "--correctness-trials", "5",
            "--performance-trials", "100",
            "--output", str(out),
        ]
        result = subprocess.run(command, text=True)
        if result.returncode != 0 or not out.is_file():
            print(f"{item['id']} transport_failure {result.returncode}", flush=True)
            continue
        payload = json.loads(out.read_text(encoding="utf-8"))
        print(f"{item['id']} status={payload.get('status')} compiled={payload.get('compiled')} "
              f"correct={payload.get('correctness')} decoy={payload.get('decoy_kernel')}", flush=True)


if __name__ == "__main__":
    main()
