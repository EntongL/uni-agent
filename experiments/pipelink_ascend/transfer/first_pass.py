"""Render a paired first-pass experiment, or run it against a local chat-completions server."""
import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen


def write_new(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2)


DEFAULT_ARMS = ("Z", "A", "B", "C")
LATENCY_FIELD = re.compile(r"implementation (\d+): [0-9]+(?:\.[0-9]+)? us")
SYSTEM = ("Write a complete Python module defining "
          "torch.nn.Module subclass ModelNew using Ascend Triton for the operator. "
          "Return only source code. Implement every supported input. No PyTorch "
          "compute fallback. The caller will independently verify your first submission.")


def hide_latencies(text):
    """C-hide keeps C's code, shapes and order, and drops every latency field."""
    hidden, count = LATENCY_FIELD.subn(r"implementation \1: withheld", text)
    if count < 1 or "fastest" in hidden.lower() or LATENCY_FIELD.search(hidden):
        raise ValueError("C-hide did not remove latency fields")
    return hidden


def evidence_for(evidence, arm):
    if arm == "C-hide":
        return hide_latencies(evidence["C"])
    if arm not in evidence:
        raise KeyError(arm)
    return evidence[arm]


def render(args):
    packs = json.loads(args.packs.read_text(encoding="utf-8"))
    evidence = packs["evidence"]
    arms = list(args.arms) if args.arms else list(DEFAULT_ARMS)
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("Need distinct arms")
    for arm in arms:
        evidence_for(evidence, arm)
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if not tasks or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Need tasks and distinct seeds")
    ids = [task["id"] for task in tasks]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", k) for k in ids):
        raise ValueError("Task IDs must be distinct safe file names")
    rng = random.Random(args.order_seed)
    requests = []
    for task in tasks:
        for seed in args.seeds:
            order = rng.sample(arms, len(arms))
            for arm in order:
                user = ("Source-task observations on Ascend:\n" + evidence_for(evidence, arm) +
                        "\n\nNew PyTorch target:\n" + task["public_spec"])
                requests.append({
                    "id": f"{task['id']}-{seed}-{arm}", "task": task["id"], "arm": arm,
                    "payload": {"model": args.model, "temperature": args.temperature, "seed": seed,
                                "max_tokens": args.max_tokens, "n": 1, "messages": [
                                    {"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": user}]}})
    args.out.mkdir(parents=True, exist_ok=False)
    write_new(args.out / "requests.json", requests)
    print(f"{len(requests)} first-pass requests rendered in {args.out}")


def run(args):
    requests = json.loads((args.run / "requests.json").read_text(encoding="utf-8"))
    for item in requests:
        job = args.run / item["id"]
        body = json.dumps(item["payload"], ensure_ascii=False).encode()
        fingerprint = hashlib.sha256(body).hexdigest()
        if (job / "done.json").is_file():
            if json.loads((job / "done.json").read_text())["request_sha256"] != fingerprint:
                raise ValueError(f"Changed request: {job}")
            continue
        # A partial or uncertain submission must be reconciled with server logs before a retry.
        job.mkdir(exist_ok=False)
        headers = {"Content-Type": "application/json"}
        if os.environ.get("POLICY_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["POLICY_API_KEY"]
        request = Request(args.base_url.rstrip("/") + "/chat/completions", body, headers)
        with urlopen(request, timeout=args.timeout) as response:
            raw = json.load(response)
        write_new(job / "response.json", raw)
        choice, = raw["choices"]
        message = choice["message"]
        content = message.get("content") or ""
        fenced = re.fullmatch(r"\s*```(?:python|py)?\s*\n(.*?)\n```\s*", content, re.DOTALL)
        if fenced:
            content = fenced.group(1)
        candidate = content.encode("utf-8")
        (job / "kernel_code.py").write_bytes(candidate)
        write_new(job / "done.json", {"request_sha256": fingerprint,
                  "code_sha256": hashlib.sha256(candidate).hexdigest(), "usage": raw.get("usage"),
                  "finish_reason": choice["finish_reason"], "tool_calls": bool(message.get("tool_calls")),
                  "empty": not content.strip()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("render")
    p.add_argument("--packs", required=True, type=Path)
    p.add_argument("--tasks", required=True, type=Path, help="Public task manifest, without evaluation data")
    p.add_argument("--arms", nargs="+", default=None,
                   help="Default Z A B C. C-hide reuses C with latencies replaced by one placeholder.")
    p.add_argument("--model", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[71])
    p.add_argument("--order-seed", type=int, default=4241)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(action=render)
    p = commands.add_parser("generate")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--base-url", required=True, help="Policy-server URL including /v1")
    p.add_argument("--timeout", type=int, default=900)
    p.set_defaults(action=run)
    args = parser.parse_args()
    args.action(args)
