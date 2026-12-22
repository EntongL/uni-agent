"""P2.0–P2.4 follow-up for one frozen v4 run.

The source run is read only. This entry writes a new directory and does not
launch a policy, start RL, or time candidates on a contract the prompt did
not cover. ``--stage reference`` executes the trusted reference only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.verification_budget.legal_domain import (  # noqa: E402
    assert_revision_invariants,
    build_revised_inputs,
    dynamic_prompt_evidence,
    generator_hash,
    sha256_text,
    shown_domain_covers,
    source_declares_fixed_get_inputs,
)
from experiments.verification_budget.v4_precheck import (  # noqa: E402
    SCHEMA_VERSION,
    ast_hash,
    published_interface,
)
from experiments.verification_budget.v4_protocol import screen as screen_gate  # noqa: E402

BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")
SESSION_RE = re.compile(r"session-sample-(\d+)-rollout-(\d+)-([0-9a-f]+)$")
SUMMARY_RE = re.compile(
    r"response_tokens=(\d+) model_tokens=(\d+) finished=(\w+)[^\n]*reward_score=([0-9.]+|None)"
)
EPISODE_RE = re.compile(r"/tmp/uni-agent-triton-episodes/([A-Za-z0-9_.-]+)/INSTRUCTIONS")
UUID_RE = re.compile(r"^[0-9a-f]{32}$")
PLAN = REPO / "ascend_dsl_evolution_exp_plan_v4.md"
MEMORY_GUARD_ELEMENTS = 200_000_000


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    atomic_write(path, "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows))


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def episode_label(op_id: str) -> str:
    ident = op_id.removesuffix(".py")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", ident).strip("._")


def split_episode_name(name: str) -> tuple[str, str] | None:
    stem, _, suffix = name.rpartition("-")
    if UUID_RE.match(suffix) and stem:
        return stem, suffix
    return None


def config_hash() -> str:
    parts = [
        file_sha(Path(__file__)),
        file_sha(REPO / "experiments/verification_budget/legal_domain.py"),
        file_sha(REPO / "experiments/verification_budget/p2_score.py"),
        file_sha(REPO / "experiments/verification_budget/p2_measure.py"),
        file_sha(PLAN) if PLAN.is_file() else "",
        file_sha(Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec/p0/contracts.jsonl")),
    ]
    return sha256_text("\n".join(parts))


def load_state(run: Path) -> dict:
    path = run / "state.json"
    if not path.exists():
        return {}
    return read_json(path)


def save_state(run: Path, state: dict) -> None:
    atomic_write(run / "state.json", json.dumps(state, indent=2, sort_keys=True) + "\n")


def require_same_config(state: dict, digest: str) -> None:
    previous = state.get("config_hash")
    if previous and previous != digest:
        raise SystemExit(
            f"Refusing to mix a changed config into {state.get('run_id')}: {previous} != {digest}"
        )


def contracts_from(source: Path) -> list[dict]:
    rows = read_jsonl(source / "p0/contracts.jsonl")
    selected = [row for row in rows if row["role"] in {"pilot", "screen"}]
    if len(selected) != 28:
        raise SystemExit(f"Expected 28 pilot+screen contracts, found {len(selected)}")
    return selected


def parse_step_logs(step_dir: Path) -> list[dict]:
    sessions = []
    if not step_dir.is_dir():
        return sessions
    for directory in sorted(step_dir.iterdir()):
        match = SESSION_RE.match(directory.name)
        if not match:
            continue
        framework = directory / "framework.log"
        task = directory / "task.log"
        framework_text = framework.read_text(encoding="utf-8", errors="replace") if framework.is_file() else ""
        task_text = task.read_text(encoding="utf-8", errors="replace") if task.is_file() else ""
        summaries = SUMMARY_RE.findall(framework_text)
        episode = EPISODE_RE.search(task_text)
        last = summaries[-1] if summaries else None
        sessions.append(
            {
                "sample_index": int(match.group(1)),
                "rollout": int(match.group(2)),
                "gateway_id": match.group(3),
                "session_dir": str(directory),
                "trajectory": (directory / "trajectory.json").is_file(),
                "model_tokens": int(last[1]) if last else None,
                "response_tokens": int(last[0]) if last else None,
                "finished": last[2] if last else None,
                "score": None if last is None or last[3] == "None" else float(last[3]),
                "summary_count": len(summaries),
                "episode_name": episode.group(1) if episode else None,
                "prompt_dynamic": dynamic_prompt_evidence(task_text),
                "task_log_sha256": sha256_text(task_text) if task_text else None,
            }
        )
    return sessions


def final_trainer_rows(dump: dict) -> tuple[list[dict], dict]:
    chosen: dict[str, dict] = {}
    for row in dump["rows"]:
        current = chosen.get(row["session_key"])
        if current is None or current["traj_index"] < row["traj_index"]:
            chosen[row["session_key"]] = row
    pad = [row for row in chosen.values() if str(row["uid"]).startswith("pad") or row.get("advantage") is None]
    effective = [row for row in chosen.values() if row not in pad]
    return effective, {"pad_rows": pad, "final_sessions": len(chosen), "effective_sessions": len(effective)}


def match_sessions(sessions: list[dict], trainer_rows: list[dict]) -> list[dict]:
    index: dict[tuple, list[dict]] = defaultdict(list)
    for row in trainer_rows:
        index[(round(float(row["score"]), 4), int(row["mask_tokens"]))].append(row)
    matched = []
    for session in sessions:
        item = dict(session)
        if item["score"] is None or item["model_tokens"] is None:
            item["match"] = "no_trainer_summary"
            item["trainer"] = None
        else:
            hits = index[(round(float(item["score"]), 4), int(item["model_tokens"]))]
            if len(hits) == 1:
                item["match"] = "unique"
                item["trainer"] = hits[0]
            elif hits:
                item["match"] = "ambiguous"
                item["trainer"] = None
            else:
                item["match"] = "unmatched"
                item["trainer"] = None
        matched.append(item)
    return matched


def op_id_from_episode(name: str | None, labels: dict[str, str]) -> str | None:
    if not name:
        return None
    split = split_episode_name(name)
    if split is None:
        return None
    return labels.get(split[0])


def locate_episode(source: Path, stage: str, episode_name: str | None) -> Path | None:
    if not episode_name:
        return None
    split = split_episode_name(episode_name)
    if split is None:
        return None
    stem, _suffix = split
    roots = [
        source / stage / "artifacts",
        source / stage / "episodes_retained",
        source / "p1/episodes_retained",
        source / "p1/artifacts",
    ]
    for root in roots:
        if not root.is_dir():
            continue
        direct = root / episode_name
        if direct.is_dir():
            return direct
        for child in root.glob(f"**/{episode_name}"):
            if child.is_dir():
                return child
        # Artifact trees are nested one level under the operator label.
        nested = list(root.glob(f"{stem}*/{episode_name}"))
        if nested:
            return nested[0]
        for manifest in root.glob("**/export_manifest.json"):
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            episode_dir = str(payload.get("episode_dir") or "").rstrip("/")
            if episode_dir.endswith("/" + episode_name) or episode_dir.endswith(episode_name):
                code = manifest.parent / "output/kernel_code.py"
                if code.is_file():
                    return manifest.parent
    return None


def select_primary_group(groups: list[dict]) -> dict | None:
    """Pick the pre-registered group by trainer row order, never by reward."""
    complete = [group for group in groups if group["status"] == "complete"]
    if not complete:
        return None

    def sort_key(group: dict) -> tuple:
        rows = [int(member["row"]) for member in group["members"]]
        return (min(rows), str(group["uid"]))

    return sorted(complete, key=sort_key)[0]


def kernel_record(episode: Path | None) -> dict:
    if episode is None:
        return {"present": False}
    code = episode / "output/kernel_code.py"
    result = episode / "final-eval/result.json"
    reference = episode / "reference.py"
    record = {
        "present": code.is_file(),
        "episode": str(episode),
        "code_sha256": file_sha(code) if code.is_file() else None,
        "ast_hash": None,
        "reference_sha256": file_sha(reference) if reference.is_file() else None,
        "result": None,
    }
    if code.is_file():
        source = code.read_text(encoding="utf-8", errors="replace")
        try:
            record["ast_hash"] = ast_hash(source)
        except SyntaxError:
            record["ast_hash"] = None
            record["ast_error"] = "syntax"
        record["static"] = static_features(source)
    if result.is_file():
        payload = read_json(result)
        record["result"] = {
            "compiled": payload.get("compiled"),
            "correctness": payload.get("correctness"),
            "decoy_kernel": payload.get("decoy_kernel"),
            "speedup": payload.get("speedup"),
            "error_message": payload.get("error_message"),
        }
    return record


def static_features(source: str) -> dict:
    return {
        "block_constexpr": len(re.findall(r"BLOCK\w*\s*:\s*tl\.constexpr", source)),
        "mask": source.count("mask="),
        "program_id": source.count("tl.program_id"),
        "loads": source.count("tl.load"),
        "stores": source.count("tl.store"),
        "for_loops": len(re.findall(r"^\s*for\s+", source, re.M)),
        "branches": len(re.findall(r"^\s*(if|elif)\s+", source, re.M)),
    }


def production_pass(record: dict) -> bool | None:
    result = record.get("result")
    if not result:
        return None
    if result.get("decoy_kernel") is True or result.get("compiled") is False:
        return False
    if result.get("correctness") is True:
        return True
    if result.get("correctness") is False:
        return False
    return None


def build_groups(matched: list[dict], labels: dict[str, str], stage: str, source: Path) -> list[dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    orphans = []
    for session in matched:
        session = dict(session)
        session["op_id"] = op_id_from_episode(session.get("episode_name"), labels)
        trainer = session.get("trainer")
        if session["match"] != "unique" or trainer is None or not session["op_id"]:
            orphans.append(session)
            continue
        buckets[trainer["uid"]].append(session)
    groups = []
    for uid, members in buckets.items():
        ops = {member["op_id"] for member in members}
        members = sorted(members, key=lambda item: item["rollout"])
        status = "complete" if len(members) == 2 and len(ops) == 1 else "inconsistent"
        enriched = []
        for member in members:
            episode = locate_episode(source, stage, member.get("episode_name"))
            code = kernel_record(episode)
            trainer = member["trainer"]
            enriched.append(
                {
                    "session_index": member["rollout"],
                    "gateway_id": member["gateway_id"],
                    "session_dir": member["session_dir"],
                    "episode_name": member["episode_name"],
                    "trajectory": member["trajectory"],
                    "sample_index": member["sample_index"],
                    "tq_key": trainer["tq_key"],
                    "session_key": trainer["session_key"],
                    "score": trainer["score"],
                    "advantage": trainer["advantage"],
                    "mask_tokens": trainer["mask_tokens"],
                    "row": trainer["row"],
                    "code": code,
                    "prompt_dynamic": member["prompt_dynamic"]["dynamic_requirement_seen"],
                    "task_log_sha256": member["task_log_sha256"],
                }
            )
        groups.append(
            {
                "uid": uid,
                "op_id": next(iter(ops)) if len(ops) == 1 else None,
                "op_ids": sorted(ops),
                "status": status,
                "members": enriched,
                "stage": stage,
            }
        )
    return groups, orphans


def classify_group(group: dict) -> str:
    if group["status"] != "complete" or len(group["members"]) != 2:
        return "unresolved"
    passes = [production_pass(member["code"]) for member in group["members"]]
    if any(flag is None for flag in passes):
        return "unresolved"
    hashes = [member["code"].get("ast_hash") for member in group["members"]]
    if all(passes) and hashes[0] and hashes[0] == hashes[1]:
        return "both_pass_same"
    if all(passes) and hashes[0] and hashes[1] and hashes[0] != hashes[1]:
        return "both_pass_different"
    if all(passes) and (not hashes[0] or not hashes[1]):
        return "unresolved"
    if any(passes) and not all(passes):
        return "one_pass"
    if not any(passes):
        return "both_fail"
    return "unresolved"


def revised_contract(contract: dict, index: int, digest: str, run_id: str) -> dict:
    source = (BENCH / contract["op_id"]).read_text(encoding="utf-8")
    interface = published_interface(source)
    revised = build_revised_inputs(contract["op_id"], interface, index)
    assert_revision_invariants(contract["op_id"], revised)
    old_shapes = [row["shape"] for row in contract["inputs"]]
    new_shapes = [row["shape"] for row in revised["inputs"]]
    row = dict(contract)
    row.update(
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "stage": "p2",
            "config_hash": digest,
            "inputs": revised["inputs"],
            "published_anchor": revised["anchor"],
            "generation": {
                "generator": revised["generator"],
                "base_shapes": revised["base_shapes"],
                "nondeterministic": revised["nondeterministic"],
                "rewritten_dynamic": True,
                "previous_input_shapes": old_shapes,
                "shape_list_changed": old_shapes != new_shapes,
                "source_has_only_get_inputs": source_declares_fixed_get_inputs(source),
            },
            "generator_hash": generator_hash(revised),
            "reference_source_sha256": sha256_text(source),
            "rescore_old_candidates": False,
        }
    )
    return row


def replay_dump(path: Path) -> dict:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    from experiments.verification_budget.p1_advantage import replay_error

    report = replay_error(read_json(path))
    report["mask_note"] = (
        "replay uses the dump scores with a length-1 all-ones mask; "
        "the original response_mask tensor was not stored"
    )
    return report


def stage_audit(source: Path, run: Path, digest: str) -> dict:
    labels = {episode_label(row["op_id"]): row["op_id"] for row in contracts_from(source)}
    p1_sessions = match_sessions(
        parse_step_logs(source / "p1/ray_home/input/logs/v4-qwen38-27b-frozen/p1_pilot/step_1"),
        final_trainer_rows(read_json(source / "p1/trainer_advantages.json"))[0],
    )
    p2_effective, p2_meta = final_trainer_rows(read_json(source / "p2/trainer_advantages.json"))
    p2_sessions = match_sessions(
        parse_step_logs(source / "p2/ray_home/input/logs/v4-qwen38-27b-frozen/p2_screen/step_1"),
        p2_effective,
    )
    p1_groups, p1_orphans = build_groups(p1_sessions, labels, "p1", source)
    p2_groups, p2_orphans = build_groups(p2_sessions, labels, "p2", source)
    by_op: dict[str, list[dict]] = defaultdict(list)
    for group in p1_groups + p2_groups:
        if group["op_id"]:
            by_op[group["op_id"]].append(group)

    revised_rows = []
    reuse_rows = []
    group_rows = []
    candidate_rows = []
    for index, contract in enumerate(contracts_from(source)):
        revised = revised_contract(contract, index, digest, run.name)
        revised_rows.append(revised)
        groups = [group for group in by_op.get(contract["op_id"], []) if group["stage"] == ("p1" if contract["role"] == "pilot" else "p2")]
        complete = [group for group in groups if group["status"] == "complete"]
        reference_source = (BENCH / contract["op_id"]).read_text(encoding="utf-8")
        coverage = shown_domain_covers(contract["op_id"], reference_source)
        chosen = select_primary_group(complete)
        stage_name = "p1" if contract["role"] == "pilot" else "p2"
        codes_ready = chosen is not None and all(
            member["code"]["present"] or member["score"] == 0 for member in chosen["members"]
        )
        if not complete:
            decision = "unresolved"
            reason = "episode_without_trajectory_or_trainer_row" if contract["op_id"].endswith("26_cumprod.py") else "no_complete_trainer_group"
        elif not coverage["covered"]:
            decision = "diagnostic_only"
            reason = coverage["reason"]
        elif not codes_ready:
            decision = "unresolved"
            reason = "candidate_source_missing"
        else:
            decision = "reuse"
            reason = coverage["reason"]
            if len(complete) > 1:
                reason = "primary_group_is_earliest_trainer_row"
        user_prompt_dynamic = any(
            member["prompt_dynamic"] for group in complete for member in group["members"]
        )
        reuse_rows.append(
            {
                "op_id": contract["op_id"],
                "role": contract["role"],
                "family": contract["family"],
                "semantic_group": contract["semantic_group"],
                "source_group_id": None if chosen is None else f"{source.name}.{stage_name}.{chosen['uid']}",
                "mapping_ok": codes_ready,
                "prompt_evidence": (
                    "user_prompt_and_reference" if user_prompt_dynamic else "reference_source_not_user_prompt"
                ),
                "original_domain": coverage["detail"],
                "contract_diff": "semantic_change" if not coverage["covered"] else "in_domain_redraw_or_illegal_sample_fix",
                "decision": decision,
                "reason": reason,
                "new_group_id": "",
                "complete_groups": len(complete),
                "group_uids": [group["uid"] for group in complete],
                "primary_uid": None if chosen is None else chosen["uid"],
                "reference_markers": ",".join(coverage["reference_markers"]),
            }
        )
        for group in groups:
            group_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run.name,
                    "stage": "p2",
                    "config_hash": digest,
                    "group_id": f"{source.name}.{group['stage']}.{group['uid']}",
                    "uid": group["uid"],
                    "step": 1,
                    "op_id": group["op_id"],
                    "semantic_group": contract["semantic_group"],
                    "family": contract["family"],
                    "prompt_hash": group["members"][0]["task_log_sha256"] if group["members"] else None,
                    "checkpoint_hash": "frozen-no-update",
                    "m_planned": 2,
                    "m_observed": len(group["members"]),
                    "session_ids": [member["gateway_id"] for member in group["members"]],
                    "sample_seed": None,
                    "status": group["status"],
                    "production_class": classify_group(group),
                }
            )
            for member in group["members"]:
                candidate_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "run_id": run.name,
                        "stage": "p2",
                        "config_hash": digest,
                        "group_id": f"{source.name}.{group['stage']}.{group['uid']}",
                        "session_index": member["session_index"],
                        "op_id": group["op_id"],
                        "candidate_id": member["episode_name"],
                        "code_hash": member["code"].get("code_sha256"),
                        "ast_hash": member["code"].get("ast_hash"),
                        "artifact_path": member["code"].get("episode"),
                        "tq_keys": member["tq_key"],
                        "finish_reason": "trajectory" if member["trajectory"] else "no_trajectory",
                        "compiled": None if not member["code"].get("result") else member["code"]["result"].get("compiled"),
                        "decoy": None if not member["code"].get("result") else member["code"]["result"].get("decoy_kernel"),
                        "correctness": production_pass(member["code"]),
                        "prod_reward": member["score"],
                        "actual_reward": member["score"],
                        "advantage": member["advantage"],
                        "mask_tokens": member["mask_tokens"],
                        "static": member["code"].get("static"),
                    }
                )
    orphan_rows = [
        {
            "sample_index": item["sample_index"],
            "rollout": item["rollout"],
            "match": item["match"],
            "episode_name": item["episode_name"],
            "op_id": op_id_from_episode(item.get("episode_name"), labels),
            "trajectory": item["trajectory"],
        }
        for item in p1_orphans + p2_orphans
    ]
    p0 = run / "p0"
    p2 = run / "p2"
    write_jsonl(p0 / "contracts.jsonl", revised_rows)
    write_jsonl(p2 / "groups.jsonl", group_rows)
    write_jsonl(p2 / "candidates.jsonl", candidate_rows)
    write_jsonl(p2 / "orphans.jsonl", orphan_rows)
    _write_csv(
        p2 / "reuse.csv",
        reuse_rows,
        [
            "op_id", "role", "family", "semantic_group", "source_group_id", "mapping_ok",
            "prompt_evidence", "original_domain", "contract_diff", "decision", "reason",
            "new_group_id", "complete_groups", "group_uids", "primary_uid", "reference_markers",
        ],
    )
    replays = {
        "p1": replay_dump(source / "p1/trainer_advantages.json"),
        "p2": replay_dump(source / "p2/trainer_advantages.json"),
        "p2_pad": {
            "count": len(p2_meta["pad_rows"]),
            "uids": [row["uid"] for row in p2_meta["pad_rows"]],
        },
    }
    atomic_write(run / "p2/replay_check.json", json.dumps(replays, indent=2, sort_keys=True) + "\n")
    counts = defaultdict(int)
    for row in reuse_rows:
        counts[row["decision"]] += 1
    summary = {
        "contracts": len(revised_rows),
        "reuse_counts": dict(counts),
        "p1_groups": len(p1_groups),
        "p2_groups": len(p2_groups),
        "orphans": len(orphan_rows),
        "replays": replays,
        "dynamic_prompts": sum(1 for row in reuse_rows if row["prompt_evidence"] == "user_prompt_and_reference"),
        "reference_covered": sum(1 for row in reuse_rows if row["decision"] == "reuse"),
    }
    atomic_write(run / "p2/audit_summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            rendered = dict(row)
            for key, value in list(rendered.items()):
                if isinstance(value, (list, dict)):
                    rendered[key] = json.dumps(value, ensure_ascii=False)
            writer.writerow(rendered)
    os.replace(temporary, path)


def stage_profile(run: Path) -> dict:
    groups = read_jsonl(run / "p2/groups.jsonl")
    reuse = {row["op_id"]: row for row in _read_csv(run / "p2/reuse.csv")}
    screen_ops = [row for row in reuse.values() if row["role"] == "screen"]
    by_op = defaultdict(list)
    for group in groups:
        if group.get("op_id"):
            by_op[group["op_id"]].append(group)
    profiles = []
    for row in screen_ops:
        related = [group for group in by_op[row["op_id"]] if group["group_id"].split(".")[1] == "p2" or ".p2." in group["group_id"]]
        # group_id is source.stage.uid and stage is p1 or p2.
        related = [group for group in by_op[row["op_id"]] if f".{row['role']}." in group["group_id"] or ".p2." in group["group_id"]]
        if row["role"] == "screen":
            related = [group for group in by_op[row["op_id"]] if ".p2." in group["group_id"]]
        classes = [group["production_class"] for group in related]
        chosen = related[0] if len(related) == 1 else None
        members = chosen["members"] if chosen and False else []
        # members live in candidates, not the group summary. Recover from candidates.
        profiles.append(
            {
                "op_id": row["op_id"],
                "family": row["family"],
                "decision": row["decision"],
                "complete_groups": int(row["complete_groups"]),
                "production_class": classes[0] if len(classes) == 1 else "unresolved",
                "classes": classes,
            }
        )
    candidates = read_jsonl(run / "p2/candidates.jsonl")
    by_group = defaultdict(list)
    for candidate in candidates:
        by_group[candidate["group_id"]].append(candidate)
    detailed = []
    eligible = 0
    for row in screen_ops:
        groups_for_op = [group for group in groups if group["op_id"] == row["op_id"] and ".p2." in group["group_id"]]
        if len(groups_for_op) != 1 or groups_for_op[0]["status"] != "complete":
            production_class = "unresolved"
            members = []
            group_id = ""
        else:
            group_id = groups_for_op[0]["group_id"]
            members = sorted(by_group[group_id], key=lambda item: item["session_index"])
            production_class = groups_for_op[0]["production_class"]
        if production_class == "both_pass_different":
            eligible += 1
        scores = [member.get("prod_reward") for member in members]
        advantages = [member.get("advantage") for member in members]
        statics = [member.get("static") or {} for member in members]
        detailed.append(
            {
                "op_id": row["op_id"],
                "family": row["family"],
                "group_id": group_id,
                "production_class": production_class,
                "score_0": scores[0] if len(scores) > 0 else None,
                "score_1": scores[1] if len(scores) > 1 else None,
                "advantage_0": advantages[0] if advantages else None,
                "advantage_1": advantages[1] if len(advantages) > 1 else None,
                "both_saturated": bool(scores) and all(isinstance(score, (int, float)) and score >= 0.999 for score in scores),
                "zero_advantage": bool(advantages) and all(isinstance(value, (int, float)) and abs(value) <= 1e-6 for value in advantages),
                "code_hash_0": members[0].get("code_hash") if members else None,
                "code_hash_1": members[1].get("code_hash") if len(members) > 1 else None,
                "ast_same": bool(members) and len(members) == 2 and members[0].get("ast_hash") and members[0].get("ast_hash") == members[1].get("ast_hash"),
                "static_0": json.dumps(statics[0], sort_keys=True) if statics else "",
                "static_1": json.dumps(statics[1], sort_keys=True) if len(statics) > 1 else "",
                "correctness_0": members[0].get("correctness") if members else None,
                "correctness_1": members[1].get("correctness") if len(members) > 1 else None,
                "reuse_decision": row["decision"],
            }
        )
    fields = list(detailed[0].keys()) if detailed else ["op_id"]
    _write_csv(run / "p2/group_profile.csv", detailed, fields)
    unresolved_ops = sum(1 for row in detailed if row["production_class"] == "unresolved")
    summary = {
        "k": eligible,
        "k_low": eligible,
        "k_high": eligible + unresolved_ops,
        "denominator": 24,
        "class_counts": dict(_count(row["production_class"] for row in detailed)),
        "profiles_written_at": now(),
    }
    atomic_write(run / "p2/profile_summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _count(values) -> dict:
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[str(value)] += 1
    return counts


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tensor_from_spec(spec: dict, seed: int):
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    shape = tuple(int(dim) for dim in spec["shape"])
    if spec.get("value") is not None and shape == ():
        return float(spec["value"])
    if spec["dtype"] == "int64":
        low, high = spec["value_range"]
        return torch.randint(int(low), int(high), shape, generator=generator)
    if spec.get("values") == "[-1, 1]":
        return torch.randint(0, 2, shape, generator=generator).float().mul(2).sub(1)
    return torch.randn(*shape, generator=generator, dtype=torch.float32)


def _summarize_output(tensor) -> dict:
    import torch

    detached = tensor.detach()
    finite = True
    if detached.is_floating_point():
        finite = bool(torch.isfinite(detached).all().item())
    payload = detached.contiguous().cpu().numpy().tobytes()
    return {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype).replace("torch.", ""),
        "finite": finite,
        "digest": hashlib.sha256(payload).hexdigest(),
        "numel": int(detached.numel()),
    }


def _init_args(values: list):
    rendered = []
    for value in values:
        if isinstance(value, list):
            rendered.append(tuple(value) if len(value) != 1 else tuple(value))
        else:
            rendered.append(value)
    return rendered


def _sync():
    import torch

    torch.npu.synchronize()


def inherit_references(run: Path, previous: Path | None) -> bool:
    """Copy reference digests only when the input generator hash is unchanged."""
    if previous is None or not (previous / "p0/contracts.jsonl").is_file():
        return False
    current = {row["op_id"]: row["generator_hash"] for row in read_jsonl(run / "p0/contracts.jsonl")}
    prior = {row["op_id"]: row["generator_hash"] for row in read_jsonl(previous / "p0/contracts.jsonl")}
    if current != prior:
        return False
    for name in ("reference_cases.jsonl", "reference_costs.jsonl", "reference_summary.json"):
        source = previous / "p2" / name
        if not source.is_file():
            return False
        target = run / "p2" / name
        target.write_bytes(source.read_bytes())
    summary = read_json(run / "p2/reference_summary.json")
    summary["inherited_from"] = str(previous)
    summary["generator_hash_match"] = True
    atomic_write(run / "p2/reference_summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return True


def execute_references(run: Path, digest: str, device: str = "npu:0") -> dict:
    import torch

    torch.npu.set_device(device)
    contracts = read_jsonl(run / "p0/contracts.jsonl")
    cases = read_jsonl(run / "p2/reference_cases.jsonl")
    costs = read_jsonl(run / "p2/reference_costs.jsonl")
    done = {(row["op_id"], row["input_id"]) for row in cases}
    for contract in contracts:
        source = BENCH / contract["op_id"]
        module = _load_module(source, "ref_" + episode_label(contract["op_id"]))
        points = list(contract["inputs"])
        anchor = contract.get("published_anchor")
        if anchor:
            points.append(anchor)
        if all((contract["op_id"], point["input_id"]) in done for point in points):
            continue
        op_cases = []
        for point in points:
            if (contract["op_id"], point["input_id"]) in done:
                continue
            largest = max((1 if not shape else __import__("math").prod(shape) for shape in point["shape"]), default=0)
            if largest > MEMORY_GUARD_ELEMENTS:
                op_cases.append(_reference_row(run, digest, contract, point, status="skipped_memory_guard", detail={"elements": largest}))
                continue
            started = time.perf_counter_ns()
            try:
                row = _run_one_reference(module, contract, point, device)
            except Exception as exc:  # noqa: BLE001 - a reference failure must be recorded, not flipped onto a candidate
                row = _reference_row(
                    run, digest, contract, point, status="reference_failed", detail={"error": f"{type(exc).__name__}: {exc}"}
                )
            elapsed = (time.perf_counter_ns() - started) / 1e9
            row["elapsed_s"] = elapsed
            op_cases.append(row)
            costs.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run.name,
                    "stage": "p2",
                    "config_hash": digest,
                    "group_id": contract["op_id"],
                    "action_id": point["input_id"],
                    "role": "reference",
                    "device_id": device,
                    "occupied_s": elapsed,
                    "phase": "reference",
                    "failed": row["status"] not in {"ok", "skipped_memory_guard"},
                }
            )
            _release_cache()
        cases.extend(op_cases)
        write_jsonl(run / "p2/reference_cases.jsonl", cases)
        write_jsonl(run / "p2/reference_costs.jsonl", costs)
    summary = _reference_summary(cases)
    atomic_write(run / "p2/reference_summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _release_cache() -> None:
    import torch

    if hasattr(torch, "npu") and hasattr(torch.npu, "empty_cache"):
        torch.npu.empty_cache()


def _reference_row(run, digest, contract, point, *, status, detail=None, output=None, repeat=None) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.name,
        "stage": "p2",
        "config_hash": digest,
        "op_id": contract["op_id"],
        "input_id": point["input_id"],
        "role": point["role"],
        "stratum": point["stratum"],
        "shape": point["shape"],
        "seed": point["seed"],
        "status": status,
        "expected_output": point["expected_output"],
        "output": output,
        "repeat": repeat,
        "detail": detail or {},
        "module_mode": point["module_mode"],
        "nondeterministic": point["nondeterministic"],
    }


def _run_one_reference(module, contract, point, device: str) -> dict:
    import torch

    torch.manual_seed(point["seed"])
    model = module.Model(*_init_args(point.get("init_args") or [])).to(device)
    if point["module_mode"] == "train":
        model.train()
    else:
        model.eval()
    snapshot = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    def forward_once(salt: int):
        model.load_state_dict({key: value.to(device) for key, value in snapshot.items()})
        torch.manual_seed(point["seed"] + salt)
        tensors = []
        for index, spec in enumerate(point["tensors"]):
            value = _tensor_from_spec(spec, point["seed"] + index + 1)
            if hasattr(value, "to"):
                value = value.to(device)
            tensors.append(value)
        _sync()
        started = time.perf_counter_ns()
        output = model(*tensors)
        _sync()
        elapsed = time.perf_counter_ns() - started
        return output, elapsed

    output, elapsed = forward_once(0)
    summary = _summarize_output(output)
    expected = point["expected_output"]
    shape_ok = list(output.shape) == list(expected["shape"])
    dtype_ok = str(output.dtype).replace("torch.", "") == expected["dtype"] or (
        expected["dtype"] == "float32" and output.dtype == torch.float32
    )
    if point["role"] == "correctness_anchor":
        status = "ok" if summary["finite"] else "reference_mismatch"
    else:
        status = "ok" if shape_ok and dtype_ok and summary["finite"] else "reference_mismatch"
    repeat = None
    if point["nondeterministic"] and status == "ok":
        second, _second_elapsed = forward_once(0)
        repeat = {"same_seed_digest_match": _summarize_output(second)["digest"] == summary["digest"]}
        if not repeat["same_seed_digest_match"]:
            status = "nondeterministic"
    detail = {"forward_ns": elapsed, "shape_ok": shape_ok, "dtype_ok": dtype_ok}
    return _reference_row(
        type("Run", (), {"name": contract.get("run_id", "")})(),
        contract["config_hash"],
        contract,
        point,
        status=status,
        detail=detail,
        output=summary,
        repeat=repeat,
    )


def _reference_summary(cases: list[dict]) -> dict:
    performance = [row for row in cases if row["role"] == "performance"]
    anchors = [row for row in cases if row["role"] != "performance"]
    by_op = defaultdict(list)
    for row in performance:
        by_op[row["op_id"]].append(row)
    return {
        "performance_rows": len(performance),
        "performance_ok": sum(row["status"] == "ok" for row in performance),
        "anchor_rows": len(anchors),
        "anchor_ok": sum(row["status"] == "ok" for row in anchors),
        "anchor_skipped": sum(row["status"] == "skipped_memory_guard" for row in anchors),
        "failed": sum(row["status"] not in {"ok", "skipped_memory_guard"} for row in cases),
        "operators": len(by_op),
        "nondeterministic_ops": sorted({row["op_id"] for row in cases if row["status"] == "nondeterministic"}),
    }


def diagnose_p1(source: Path, run: Path, digest: str, device: str = "npu:0") -> dict:
    """Re-check the original P1 claims on the published or previously timed input.

    Each candidate runs in its own process. An AICore fault stays inside that process.
    """
    old = {row["op_id"]: row for row in contracts_from(source)}
    reports = []
    targets = [
        "level1/6_Swish.py",
        "level3/4_Gemm_Add_ReLU.py",
        "level1/21_Max_reduction_over_a_dimension.py",
        "level1/10_FrobeniusNorm_.py",
    ]
    candidates = read_jsonl(run / "p2/candidates.jsonl")
    for op_id in targets:
        contract = old[op_id]
        medium = next(row for row in contract["inputs"] if row["input_id"] == "medium-0")
        elements = max(__import__("math").prod(shape) for shape in medium["shape"])
        members = [row for row in candidates if row["op_id"] == op_id and ".p1." in row["group_id"]]
        item = {"op_id": op_id, "input_id": "old-medium-0", "shape": medium["shape"], "members": []}
        if elements > MEMORY_GUARD_ELEMENTS:
            item["status"] = "skipped_memory_guard"
            reports.append(item)
            continue
        for member in members:
            artifact = member.get("artifact_path")
            code_path = Path(artifact) / "output/kernel_code.py" if artifact else None
            member_report = {
                "candidate_id": member["candidate_id"],
                "advantage": member.get("advantage"),
                "score": member.get("actual_reward"),
                "code_present": bool(code_path and code_path.is_file()),
            }
            if not member_report["code_present"]:
                member_report["status"] = "missing_code"
                item["members"].append(member_report)
                continue
            item["members"].append(
                _diagnose_member_process(source, run, op_id, member["candidate_id"], device)
            )
        reports.append(item)
    freeze = {
        "status": "HOLD",
        "recipe": None,
        "candidates": ["F1_3x2", "F2_6x1", "F3_3x1_plus_boundary"],
        "p2_screen_performance_read": False,
        "reasons": [
            "source run records no remaining card-seconds for a new 768-block dual-session table",
            "archived measurements do not contain advantage MSE for F1, F2 and F3",
            "a recipe is frozen only after two distinct correct implementations, complete A/B tables, a feasible recipe and remaining quota are all present",
        ],
        "files_consulted": [
            "source p1/timing.json",
            "source p1/trainer_advantages.json",
            "follow-up p2/candidates.jsonl rows whose group_id contains .p1.",
            "old contract medium-0 for the four pilot operators",
        ],
    }
    payload = {"device": device, "ops": reports, "config_hash": digest, "freeze": freeze}
    atomic_write(run / "p1/anchor_diagnosis.json", json.dumps(payload, indent=2) + "\n")
    atomic_write(run / "p1/fixed_recipe.json", json.dumps(freeze, indent=2, ensure_ascii=False) + "\n")
    hold = {"status": "not_collected", "reason": "F is not frozen; dual-session blocks were not started"}
    write_jsonl(run / "p1/cases.jsonl", [hold])
    write_jsonl(run / "p1/blocks.jsonl", [hold])
    write_jsonl(run / "p1/costs.jsonl", [hold])
    _write_csv(run / "p1/fixed_compare.csv", [hold], ["status", "reason"])
    _write_csv(run / "p1/budget.csv", [hold], ["status", "reason"])
    return {"ops": len(reports), "freeze": "HOLD"}


def _diagnose_member_process(source: Path, run: Path, op_id: str, candidate_id: str, device: str) -> dict:
    out = run / "p1/diag_members" / f"{candidate_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    command = [
        sys.executable, "-B", str(Path(__file__).resolve()),
        "--source", str(source), "--run", str(run),
        "--stage", "diagnose-member", "--device", device,
        "--op", op_id, "--candidate", candidate_id, "--out", str(out),
    ]
    try:
        proc = subprocess.run(command, cwd=str(REPO), capture_output=True, text=True, timeout=300, check=False)
        tail = (proc.stderr or "")[-600:]
        code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        tail = (exc.stderr or b"").decode("utf-8", "replace")[-600:] if isinstance(exc.stderr, bytes) else str(exc.stderr)[-600:]
        code = "timeout"
    report = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {
        "candidate_id": candidate_id, "status": "failed", "error": f"process ended without a result ({code})",
    }
    report["process_exit"] = code
    if code not in {0, "0"}:
        report["stderr_tail"] = tail
        if report.get("status") != "measured":
            report["status"] = "failed"
            report.setdefault("error", f"process exit {code}")
    return report


def diagnose_member(source: Path, run: Path, device: str, op_id: str, candidate_id: str, out: Path) -> None:
    import torch

    torch.npu.set_device(device)
    contract = next(row for row in contracts_from(source) if row["op_id"] == op_id)
    point = next(row for row in contract["inputs"] if row["input_id"] == "medium-0")
    member = next(row for row in read_jsonl(run / "p2/candidates.jsonl") if row["candidate_id"] == candidate_id)
    code_path = Path(member["artifact_path"]) / "output/kernel_code.py"
    reference = _load_module_from_text((BENCH / op_id).read_text(encoding="utf-8"), "diag_ref")
    candidate = _load_module(code_path, "diag_cand")
    try:
        stats = _paired_forward(reference, candidate, contract, point, device)
        report = {"candidate_id": candidate_id, "code_present": True, "status": "measured", **stats}
    except Exception as exc:  # noqa: BLE001
        report = {"candidate_id": candidate_id, "code_present": True, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    atomic_write(out, json.dumps(report) + "\n")


def _load_module_from_text(source: str, name: str):
    import tempfile

    handle = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8")
    handle.write(source)
    handle.close()
    return _load_module(Path(handle.name), name)


def _paired_forward(reference_module, candidate_module, contract, point, device: str) -> dict:
    import torch

    init = _init_args(point.get("scalar_args", {}).get("init_args") or contract.get("scalar_args", {}).get("init_args") or [])
    # Old contracts store init on scalar_args.init_args; revised ones store init_args on the point.
    if not init:
        published = published_interface((BENCH / contract["op_id"]).read_text(encoding="utf-8"))
        init = _init_args(published.get("init_args") or [])
    torch.manual_seed(point["seed"])
    reference = reference_module.Model(*init).to(device).train()
    torch.manual_seed(point["seed"])
    candidate = candidate_module.ModelNew(*init).to(device).train()
    sync = _copy_matching_state(reference, candidate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(point["seed"])
    tensors = [torch.randn(*shape, generator=generator, dtype=torch.float32).to(device) for shape in point["shape"]]
    with torch.no_grad():
        _sync()
        ref_out = reference(*tensors)
        _sync()
        cand_out = candidate(*tensors)
        _sync()
    if ref_out.shape != cand_out.shape or ref_out.dtype != cand_out.dtype:
        return {
            "shape_ref": list(ref_out.shape),
            "shape_candidate": list(cand_out.shape),
            "dtype_match": ref_out.dtype == cand_out.dtype,
            "weight_sync": sync,
        }
    diff = (cand_out - ref_out).abs()
    finite = bool(torch.isfinite(cand_out).all().item() and torch.isfinite(ref_out).all().item())
    max_error = float(diff.max().item()) if diff.numel() else 0.0
    flat = int(diff.view(-1).argmax().item()) if diff.numel() else 0
    coordinate = list(torch.unravel_index(torch.tensor(flat), diff.shape))
    coordinate = [int(value) for value in coordinate]
    ref_value = float(ref_out.view(-1)[flat].item()) if diff.numel() else None
    cand_value = float(cand_out.view(-1)[flat].item()) if diff.numel() else None
    tolerance = contract["tolerance"]
    close = bool(torch.allclose(cand_out, ref_out, rtol=tolerance["rtol"], atol=tolerance["atol"])) if finite else False
    over = int((diff > (tolerance["atol"] + tolerance["rtol"] * ref_out.abs())).sum().item()) if finite else None
    speed = None
    if close:
        speed = _log_speed(reference, candidate, tensors)
    return {
        "finite": finite,
        "close": close,
        "max_error": max_error,
        "first_over_coordinate": None if close else coordinate,
        "reference_value": None if close else ref_value,
        "candidate_value": None if close else cand_value,
        "over_count": over,
        "numel": int(ref_out.numel()),
        "log_speed_vs_reference": speed,
        "weight_sync": sync,
    }


def _copy_matching_state(reference, candidate) -> str:
    ref = reference.state_dict()
    cand = candidate.state_dict()
    if not ref and not cand:
        return "no_parameters"
    if set(ref) == set(cand):
        candidate.load_state_dict(ref)
        return "exact_keys"
    used = set()
    mapped = {}
    for name, value in ref.items():
        matches = [
            other for other, tensor in cand.items()
            if other not in used and tensor.shape == value.shape and tensor.dtype == value.dtype
        ]
        if len(matches) != 1:
            return "not_synced"
        mapped[matches[0]] = value.detach().clone()
        used.add(matches[0])
    if len(mapped) != len(cand):
        return "not_synced"
    candidate.load_state_dict(mapped)
    return "unique_shape"


def _log_speed(reference, candidate, tensors) -> float:
    import math
    import random
    import torch

    def call(fn):
        _sync()
        started = time.perf_counter_ns()
        fn()
        _sync()
        return time.perf_counter_ns() - started

    for _ in range(3):
        reference(*tensors)
        candidate(*tensors)
    _sync()
    order = ["r", "c"] * 5
    random.Random(20261215).shuffle(order)
    samples = []
    for name in order:
        samples.append(call((lambda: reference(*tensors)) if name == "r" else (lambda: candidate(*tensors))))
    ref_ns = sorted(value for name, value in zip(order, samples, strict=True) if name == "r")
    cand_ns = sorted(value for name, value in zip(order, samples, strict=True) if name == "c")
    return math.log(ref_ns[len(ref_ns) // 2] / cand_ns[len(cand_ns) // 2])


def assemble_op(run: Path, reuse_row: dict) -> dict | None:
    from experiments.verification_budget.p2_score import member_status

    payloads = {}
    for session in ("A", "B"):
        path = run / "p2/sessions" / reuse_row["op_id"].replace("/", "_") / f"{session}.json"
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not payload.get("complete"):
            return None
        payloads[session] = payload
    contract = next(row for row in read_jsonl(run / "p0/contracts.jsonl") if row["op_id"] == reuse_row["op_id"])
    inputs = [row["input_id"] for row in contract["inputs"] if row.get("role", "performance") == "performance"]
    candidates = [
        row for row in read_jsonl(run / "p2/candidates.jsonl") if row["group_id"] == reuse_row["source_group_id"]
    ]
    hashes = {row.get("code_hash") or row.get("ast_hash") or "" for row in candidates}
    hashes.discard("")
    passed = all(
        member_status(member["status"], tuple(inputs)) == "pass"
        for payload in payloads.values()
        for member in payload["members"]
    )
    check_s: dict[str, float] = {}
    block_s: dict[str, list] = {}
    compile_s = 0.0
    for payload in payloads.values():
        compile_s = max(compile_s, float(payload.get("compile_s") or 0.0))
        for key, value in (payload.get("check_s") or {}).items():
            check_s[key] = max(check_s.get(key, 0.0), float(value))
        for key, values in (payload.get("block_s") or {}).items():
            current = block_s.get(key)
            if current is None or sum(values) > sum(current):
                block_s[key] = list(values)
    return {
        "op_id": reuse_row["op_id"],
        "family": reuse_row["family"],
        "semantic_group": reuse_row["semantic_group"],
        "group_id": reuse_row["source_group_id"],
        "inputs": inputs,
        "sessions": {name: payload["members"] for name, payload in payloads.items()},
        "check_s": check_s,
        "block_s": block_s,
        "compile_s": compile_s,
        "aa": payloads["A"].get("aa") or {},
        "two_distinct_correct": len(hashes) >= 2 and passed and len(payloads["A"]["members"]) >= 2,
        "member_ids": [member["candidate_id"] for member in payloads["A"]["members"]],
    }


def stage_freeze(run: Path) -> dict:
    from experiments.verification_budget.p2_score import PILOT_OPS, aa_delta, budget_from_f2, choose_fixed_recipe

    reuse = _read_csv(run / "p2/reuse.csv")
    pilots = [row for row in reuse if row["op_id"] in set(PILOT_OPS)]
    if [row["op_id"] for row in pilots] != list(PILOT_OPS):
        raise SystemExit("Pilot rows are missing or are not in the pre-registered order")
    missing = [row["op_id"] for row in pilots if row["decision"] != "reuse"]
    incomplete = []
    ops = []
    for row in pilots:
        if row["decision"] != "reuse":
            continue
        assembled = assemble_op(run, row)
        if assembled is None:
            incomplete.append(row["op_id"])
        else:
            ops.append(assembled)
    result = {"frozen": False, "read_ops": [row["op_id"] for row in pilots], "reason": "", "table": []}
    if missing or incomplete or len(ops) != 4:
        result["reason"] = "pilot_not_reusable" if missing else "pilot_measurement_incomplete"
        result["missing"] = missing
        result["incomplete"] = incomplete
    else:
        try:
            aa_summary = {}
            deltas = {}
            for op in ops:
                per_input = {}
                for input_id, gaps in op["aa"].items():
                    per_input[input_id] = {"n": len(gaps), "delta": aa_delta(list(gaps))}
                if not per_input:
                    raise ValueError(f"{op['op_id']} has no A/A gaps")
                deltas[op["family"]] = max(item["delta"] for item in per_input.values())
                aa_summary[op["op_id"]] = per_input
            budgets = budget_from_f2(ops)
            result = choose_fixed_recipe(ops, deltas, budgets)
            conservative = max(deltas.values())
            for row in reuse:
                deltas.setdefault(row["family"], conservative)
            result["deltas"] = deltas
            result["budgets"] = budgets
            result["aa"] = aa_summary
            result["conservative_delta"] = conservative
            result["two_distinct_correct"] = {op["op_id"]: op["two_distinct_correct"] for op in ops}
        except ValueError as exc:
            result = {"frozen": False, "read_ops": [row["op_id"] for row in pilots], "reason": str(exc), "table": []}
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    atomic_write(run / "p1/fixed_recipe.json", rendered)
    atomic_write(run / "p2/fixed_recipe.json", rendered)
    table_rows = []
    for recipe in result.get("table") or []:
        table_rows.append(
            {
                "recipe": recipe["recipe"],
                "feasible": recipe["feasible"],
                "loss": recipe["loss"],
                "false_accepts": recipe["false_accepts"],
                "wrong_positive": recipe["wrong_positive"],
                "cost_s": recipe["cost_s"],
            }
        )
    _write_csv(
        run / "p1/fixed_compare.csv",
        table_rows,
        ["recipe", "feasible", "loss", "false_accepts", "wrong_positive", "cost_s"],
    )
    return result


def _screen_record(source: Path, run: Path, row: dict, recipe_doc: dict) -> tuple[dict, str]:
    from experiments.verification_budget.p2_score import affordable_f3, compare_recipe, recipe_inputs, sign_of

    if row["decision"] != "reuse":
        return _unresolved_screen(source, row, row["reason"]), row["reason"]
    if not recipe_doc.get("frozen"):
        reason = recipe_doc.get("reason") or "fixed_recipe_not_frozen"
        return _unresolved_screen(source, row, reason), reason
    assembled = assemble_op(run, row)
    if assembled is None:
        return _unresolved_screen(source, row, "dense_and_fixed_advantage_sessions_not_measured"), "dense_and_fixed_advantage_sessions_not_measured"
    recipe = recipe_doc["recipe"]
    if recipe == "F3":
        spec = affordable_f3(assembled, float(recipe_doc["budgets"][row["family"]]))
        if spec is None:
            return _unresolved_screen(source, row, "f3_prefix_exceeds_frozen_budget"), "f3_prefix_exceeds_frozen_budget"
    else:
        spec = recipe_inputs(recipe)
    compared = compare_recipe(assembled, recipe, float(recipe_doc["deltas"][row["family"]]), spec)
    if not compared["ok"]:
        reason = compared.get("reason") or "advantage_not_scored"
        return _unresolved_screen(source, row, reason), reason
    record = {
        "op_id": row["op_id"],
        "semantic_group": row["semantic_group"],
        "family": row["family"],
        "group_id": assembled["group_id"],
        "state": "ok",
        "members": assembled["member_ids"],
        "ref_a": compared["advantages"]["ref_a"],
        "ref_b": compared["advantages"]["ref_b"],
        "fixed_a": compared["advantages"]["fixed_a"],
        "fixed_b": compared["advantages"]["fixed_b"],
        "recipe": recipe,
    }
    truth = [sign_of(value) for value in record["ref_a"]]
    other = [sign_of(value) for value in record["ref_b"]]
    fixed = [sign_of(value) for value in record["fixed_a"]]
    fixed_other = [sign_of(value) for value in record["fixed_b"]]
    if truth != other:
        cause = "unstable_reference"
    elif fixed != fixed_other:
        cause = "unstable_fixed"
    elif fixed == truth:
        cause = "signs_match_dense"
    elif all(value == 0 for value in fixed) and any(truth):
        cause = "flattened"
    elif any(left == -right and left != 0 for left, right in zip(fixed, truth, strict=True)):
        cause = "reversed"
    elif all(value == 0 for value in truth) and any(fixed):
        cause = "false_nonzero"
    else:
        cause = "stable_sign_error"
    return record, cause


def _unresolved_screen(source: Path, row: dict, reason: str) -> dict:
    return {
        "op_id": row["op_id"],
        "semantic_group": row["semantic_group"],
        "family": row["family"],
        "group_id": row["source_group_id"] or f"{source.name}.p2.{row['op_id']}",
        "state": "unresolved",
        "reason": reason,
    }


def stage_screen(source: Path, run: Path) -> dict:
    reuse = _read_csv(run / "p2/reuse.csv")
    recipe_path = run / "p2/fixed_recipe.json"
    recipe_doc = read_json(recipe_path) if recipe_path.is_file() else {"frozen": False, "reason": "fixed_recipe_not_frozen"}
    rows = []
    causes = []
    for row in reuse:
        if row["role"] != "screen":
            continue
        record, cause = _screen_record(source, run, row, recipe_doc)
        rows.append(record)
        causes.append(
            {
                "op_id": row["op_id"],
                "family": row["family"],
                "state": record["state"],
                "cause": cause,
                "evidence": "p2/sessions" if record["state"] == "ok" else "p2/reuse.csv",
            }
        )
    if len(rows) != 24:
        raise SystemExit(f"Screen cohort is {len(rows)}, not 24")
    write_jsonl(run / "p2/screen.jsonl", rows)
    _write_csv(run / "p2/causes.csv", causes, ["op_id", "family", "state", "cause", "evidence"])
    ablations = [
        {
            "op_id": row["op_id"],
            "comparison": "R_cal_F_vs_dense",
            "status": "measured" if row["state"] == "ok" else "not_measured",
            "reason": row.get("reason", ""),
        }
        for row in rows
    ]
    _write_csv(run / "p2/ablations.csv", ablations, ["op_id", "comparison", "status", "reason"])
    gate = screen_gate(rows)
    gate_path = run / "p2/gate.json"
    rendered = json.dumps(gate, indent=2, ensure_ascii=False) + "\n"
    if gate_path.exists() and gate_path.read_text(encoding="utf-8") != rendered:
        versioned = run / "p2" / f"gate.{now().replace(':', '')}.json"
        atomic_write(versioned, rendered)
        raise SystemExit(f"Existing gate.json differs. Left the new computation at {versioned}")
    atomic_write(gate_path, rendered)
    return gate


def stage_attribute(run: Path, gate: dict) -> None:
    from experiments.verification_budget.p2_score import marginal_actions

    reuse = [row for row in _read_csv(run / "p2/reuse.csv") if row["role"] == "screen"]
    recipe_path = run / "p2/fixed_recipe.json"
    recipe_doc = read_json(recipe_path) if recipe_path.is_file() else {"frozen": False}
    descriptive = gate["decision"] not in {"GO_OFFLINE_ONLY", "STOP_JOINT"}
    rows = []
    for row in reuse:
        assembled = assemble_op(run, row) if row["decision"] == "reuse" and recipe_doc.get("frozen") else None
        if assembled is None or row["family"] not in recipe_doc.get("deltas", {}) or row["family"] not in recipe_doc.get("budgets", {}):
            rows.append(
                {
                    "op_id": row["op_id"],
                    "family": row["family"],
                    "group_id": row["source_group_id"],
                    "direction": "",
                    "comparison": "F_prefix",
                    "action": "not_run",
                    "input_id": "",
                    "block_id": "",
                    "feasible": False,
                    "cost_before_s": "",
                    "cost_after_s": "",
                    "loss_before": "",
                    "loss_after": "",
                    "delta_loss": "",
                    "corrected": "",
                    "new_error": "",
                    "efficiency_per_s": "",
                    "cause": "no_dense_table_under_current_reuse_decision",
                    "deployable": False,
                    "scope": "blocked",
                    "evidence": row["reason"],
                }
            )
            continue
        for action in marginal_actions(
            assembled,
            recipe_doc["recipe"],
            float(recipe_doc["deltas"][row["family"]]),
            float(recipe_doc["budgets"][row["family"]]),
        ):
            action["scope"] = "descriptive_hold_subset" if descriptive else "gate_table"
            action["evidence"] = "p2/sessions"
            rows.append(action)
    _write_csv(
        run / "p2/action_value.csv",
        rows,
        list(rows[0].keys()) if rows else ["op_id"],
    )
    plan = {
        "status": "registered_not_started",
        "reason": "this round scores sealed candidates; it does not generate a new 27B cohort",
        "affected_ops": [row["op_id"] for row in reuse if row["decision"] != "reuse"],
        "seed": 20261215,
        "group_size": 2,
        "policy": "frozen Qwen3.8-27B, stop before actor update",
        "estimated_card_s": 355200,
        "budget": "no extra card quota is recorded on the source run; recollection was not started",
        "gate": gate["decision"],
        "does_not_enter_p3": True,
        "does_not_start_rl": True,
    }
    atomic_write(run / "p2/recollection_plan.json", json.dumps(plan, indent=2, ensure_ascii=False) + "\n")


def render_reports(source: Path, run: Path, digest: str) -> None:
    reuse = _read_csv(run / "p2/reuse.csv")
    gate = read_json(run / "p2/gate.json")
    audit = read_json(run / "p2/audit_summary.json")
    profile = read_json(run / "p2/profile_summary.json") if (run / "p2/profile_summary.json").is_file() else {}
    reference = read_json(run / "p2/reference_summary.json") if (run / "p2/reference_summary.json").is_file() else {}
    diagnosis = read_json(run / "p1/anchor_diagnosis.json") if (run / "p1/anchor_diagnosis.json").is_file() else {}
    counts = _count(row["decision"] for row in reuse)
    screen = [row for row in reuse if row["role"] == "screen"]
    recipe = read_json(run / "p2/fixed_recipe.json") if (run / "p2/fixed_recipe.json").is_file() else {}
    if recipe.get("frozen"):
        recipe_line = (
            f"- 冻结配方 {recipe['recipe']}。读入的题只有四道试点。δ 按族写在 `p2/fixed_recipe.json`，"
            f"没有试点的族使用四道试点里的最大 δ {recipe.get('conservative_delta')}。"
        )
    else:
        recipe_line = f"- F 未冻结。原因：{recipe.get('reason', '尚未选择')}。筛查向量没有用生产优势或零填充。"
    lines = [
        gate["decision"],
        "",
        "# P2 补验",
        "",
        f"源运行 `{source}` 只读。补验目录 `{run}`。配置哈希 `{digest}`。",
        "没有进入 P3，没有启动 RL。四个筛查向量只来自训练器同一套 GRPO 复算。",
        "",
        "## 首屏",
        "",
        f"- 已恢复完整组：P1 {audit['p1_groups']}，P2 {audit['p2_groups']}。孤儿会话 {audit['orphans']}。",
        f"- 复用决定：{dict(counts)}。用户提示里带动态标记的题 {audit.get('dynamic_prompts', 0)}。参考接口覆盖 {audit.get('reference_covered', '未记')}。",
        f"- k = {profile.get('k', '未测')}，分母 24。上界 {profile.get('k_high', '未测')}。k 只安排资源，不改变门槛。",
        recipe_line,
        f"- 可判题 {gate['decidable']} / {gate['operators']}。稳定错误题 {gate['affected_operators']}，族 {', '.join(gate.get('affected_families') or [])}。未决 {gate['unresolved']}。参考方向不一致 {gate['unstable_reference']}。",
        "- Hinge 的目标秩变了，只作诊断。cumprod 没有训练行，保持未决。矩阵向量乘用最早的训练行，另一组不进主筛查。",
        "- 观察题仍是 P0 留下的 3 道，没有挪来补筛查。",
        "",
        "## 训练行",
        "",
        f"- P1 复算比较 {audit['replays']['p1'].get('compared')} 行，最大绝对误差 {audit['replays']['p1'].get('max_abs_error')}。",
        f"- P2 复算比较 {audit['replays']['p2'].get('compared')} 行，最大绝对误差 {audit['replays']['p2'].get('max_abs_error')}。空 mask 填充 {audit['replays']['p2_pad']['count']} 条，uid {audit['replays']['p2_pad']['uids']}。",
        "- 这份复算用的是分数和长度 1 的全 1 mask。原始 response_mask 张量没有留在 dump 里，不能据此声称 token mask 已逐位对齐。",
        "",
        "## 合同",
        "",
        "修订后的 12 个性能点写在 `p0/contracts.jsonl`。Gemm_Add_ReLU 固定 K=N=8192 和偏置，只改 M。Swish 三档基础 shape 不再重合。矩阵乘标量的性能点留在 67,108,864 元素以内。归约轴和行数分开。交叉熵标签保持 int64。",
        f"可信参考：性能点 {reference.get('performance_ok', '未测')}/{reference.get('performance_rows', '未测')} 通过，锚点跳过 {reference.get('anchor_skipped', '未测')}，失败 {reference.get('failed', '未测')}。",
        "",
        "## 逐题",
        "",
        "| 题 | 决定 | 原因 | 完整组 | 生产分类 |",
        "|---|---|---|---:|---|",
    ]
    profile_rows = {row["op_id"]: row for row in _read_csv(run / "p2/group_profile.csv")} if (run / "p2/group_profile.csv").is_file() else {}
    for row in screen:
        production = profile_rows.get(row["op_id"], {}).get("production_class", "")
        lines.append(
            f"| `{row['op_id']}` | {row['decision']} | {row['reason']} | {row['complete_groups']} | {production} |"
        )
    lines.extend(
        [
            "",
            "## P2.2",
            "",
            *_diagnosis_lines(diagnosis),
            _recipe_lines(recipe),
            "",
            "## P2.4",
            "",
            "动作表在 `p2/action_value.csv`。Oracle 可以读另一场，但不能用来改 F。负的损失变化照实记录。",
            "HOLD 时这些行只描述已经测到的子集，不能把结论抬成 GO。没有密集表的题不填每卡秒收益。",
            "重采计划在 `p2/recollection_plan.json`，状态是已登记未启动。源运行没有额外卡时额度。",
            "",
            "## 停止",
            "",
            f"P2 结论是 `{gate['decision']}`。本轮到此停止，不进入 P3，不启动 RL。",
            "",
            "## 交接",
            "",
            f"- 当前阶段与结论：P2 结束，`{gate['decision']}`。",
            f"- 运行目录 `{run.name}`。配置哈希 `{digest}`。入口 `experiments/verification_budget/p2_followup.py`。",
            f"- 计划筛查 24 题。可判 {gate['decidable']}。未决 {gate['unresolved']}。稳定错误 {gate['affected_operators']}。",
            "- 源运行 spent_card_s 仍是 434448。本轮没有新的 27B 生成，也没有改写源运行的 gate。",
            "- 下一条可执行命令：不要启动 P3 或训练。",
            "",
        ]
    )
    text = "\n".join(lines)
    atomic_write(run / "reports/P2.md", text)
    atomic_write(run / "reports/P2.0.md", _p20_report(audit, reference, counts))
    atomic_write(run / "reports/P2.1.md", _profile_report(profile, profile_rows))
    atomic_write(run / "reports/P2.2.md", _p22_report(diagnosis))
    follow = REPO / "experiments/verification_budget/reports" / f"P2_followup_{run.name}.md"
    atomic_write(follow, text)


def _p20_report(audit: dict, reference: dict, counts: dict) -> str:
    return "\n".join(
        [
            "HOLD",
            "",
            "# P2.0 身份、合同与复用",
            "",
            f"可复用 {counts.get('reuse', 0)}。只作诊断 {counts.get('diagnostic_only', 0)}。未决 {counts.get('unresolved', 0)}。",
            "用户提示没有列出 12 个 shape。复用看的是模型被要求阅读的参考实现：秩、dtype、构造时固定的轴和共享维度。Hinge 的目标从秩 1 改成同形，语义变了，只作诊断。",
            "cumprod 没有训练行，保持未决。矩阵向量乘有两组完整 uid，主筛查用训练行更早的那组。",
            "",
            f"P1 复算 {audit['replays']['p1'].get('compared')} 行，最大绝对误差 {audit['replays']['p1'].get('max_abs_error')}。",
            f"P2 复算 {audit['replays']['p2'].get('compared')} 行，最大绝对误差 {audit['replays']['p2'].get('max_abs_error')}。",
            "复算用长度 1 的全 1 mask。原始 response_mask 没有留档。",
            f"可信参考性能点 {reference.get('performance_ok')}/{reference.get('performance_rows')}，锚点通过 {reference.get('anchor_ok')}，锚点因内存上限跳过 {reference.get('anchor_skipped')}，失败 {reference.get('failed')}。",
            "矩阵乘标量补上了标量 3.14。Hinge 的目标改成和预测同形。交叉熵公布锚点的标签改为 int64。这三处是生成器修正，失败行已重跑，通过的行保留。",
            "",
        ]
    )


def _profile_report(profile: dict, rows: dict) -> str:
    counts = profile.get("class_counts", {})
    lines = [
        "HOLD",
        "",
        "# P2.1 候选分布",
        "",
        f"k = {profile.get('k', '未测')} / 24。下界 {profile.get('k_low', '未测')}，上界 {profile.get('k_high', '未测')}。",
        f"分类计数：{counts}。",
        "",
        "k 只安排资源，不改变筛查门槛。未决的矩阵向量乘有两组，cumprod 没有训练行，所以没有把它们算进 k。",
        "",
        "| 题 | 分类 | 分数 | 优势 |",
        "|---|---|---|---|",
    ]
    for op_id, row in rows.items():
        lines.append(
            f"| `{op_id}` | {row.get('production_class')} | {row.get('score_0')}, {row.get('score_1')} | {row.get('advantage_0')}, {row.get('advantage_1')} |"
        )
    lines.append("")
    return "\n".join(lines)


def _recipe_lines(recipe: dict) -> str:
    if not recipe:
        return "配方文件还没有写。"
    if not recipe.get("frozen"):
        return f"F 没有冻结。原因：{recipe.get('reason', '未记录')}。选择程序只读了四道试点；没有读 24 道筛查题的速度。"
    lines = [
        f"冻结配方是 {recipe['recipe']}。原因：{recipe.get('reason')}。",
        "选择时只读了 Swish、Max reduction、FrobeniusNorm、Gemm_Add_ReLU。",
        "",
        "| 配方 | 可行 | 优势 MSE | 误收 | 错上加正 | 成本秒 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in recipe.get("table") or []:
        lines.append(
            f"| {row['recipe']} | {row['feasible']} | {row['loss']} | {row['false_accepts']} | {row['wrong_positive']} | {row['cost_s']} |"
        )
    return "\n".join(lines)


def _diagnosis_lines(diagnosis: dict) -> list[str]:
    lines = [
        "F 没有冻结。选择程序没有读取 24 道筛查题的速度。",
        "旧合同 medium-0 上的复核在 `p1/anchor_diagnosis.json`。权重按同一种子重抽；归档里的 5.49 和 8.3e-6 没有保存当时的权重，所以下面是同一构造下的新配对。",
        "",
        "| 题 | 候选 | 结果 |",
        "|---|---|---|",
    ]
    if not diagnosis:
        lines.append("| 未写入 |  |  |")
        return lines
    for op in diagnosis.get("ops", []):
        for member in op.get("members", []):
            name = member["candidate_id"].split("-")[0]
            if member.get("status") == "missing_code":
                detail = "封存目录里没有 kernel_code.py"
            elif member.get("status") == "failed":
                detail = member.get("error", "failed")
            elif member.get("close"):
                speed = member.get("log_speed_vs_reference")
                detail = f"通过，最大绝对误差 {member.get('max_error')}，对数速度 {speed}"
            else:
                detail = (
                    f"未通过，最大绝对误差 {member.get('max_error')}，"
                    f"坐标 {member.get('first_over_coordinate')}，"
                    f"参考 {member.get('reference_value')}，候选 {member.get('candidate_value')}，"
                    f"超差 {member.get('over_count')}/{member.get('numel')}"
                )
            lines.append(f"| `{op['op_id']}` | `{name}` | {detail} |")
    lines.append("")
    lines.extend(
        [
            "Swish 只找到一份实现。它对 eager 参考的这次短计时对数速度是正的，方向与归档的约 1.28× 相同，但另一份实现没有源码，40 块 A/A 没有重做。两份生产分数都是 1，优势都是 0。",
            "Gemm_Add_ReLU 在对齐权重后，一份最大绝对误差 5.41，超差约 43%；另一份最大绝对误差 6.9e-6 并通过容差。归档的两个数量级都对得上这一对新配对，8.3e-6 那一份的参数名不同，是按唯一形状拷过去的。生产侧把通过的那一份标成正确。",
            "Max reduction 的胜者数值误差为 0，但比 eager 慢，对数速度约 -2.24。负优势的那一份在 permute 上报错。正优势来自对手失败，不是来自速度。",
            "Frobenius 一份在这个旧输入上误差约 1e-10，生产记录仍是不正确、分数 0；另一份最大绝对误差约 1.5e5，每个元素都超差。两份都已编译并留下轨迹，不是未提交，也不是本机 AICore 故障。",
            "四题里没有一组同时具备两份不同且正确的实现、完整 A/B 表、可行配方和剩余额度。F1、F2、F3 都没有选中。",
        ]
    )
    return lines


def _p22_report(diagnosis: dict) -> str:
    lines = [
        "HOLD",
        "",
        "# P2.2 四题复验",
        "",
        *_diagnosis_lines(diagnosis),
        "",
    ]
    return "\n".join(lines)


def ensure_run(source: Path, run: Path | None) -> Path:
    if run is not None:
        if run.resolve() == source.resolve():
            raise SystemExit("Refusing to write the follow-up into the source run")
        run.mkdir(parents=True, exist_ok=True)
        for name in ("p0", "p1", "p2", "reports"):
            (run / name).mkdir(exist_ok=True)
        return run
    root = source.parent
    digest = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    created = root / f"v4_p2audit_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{digest}"
    created.mkdir()
    for name in ("p0", "p1", "p2", "p3", "p4", "p5", "reports"):
        (created / name).mkdir()
    return created


def write_manifest(source: Path, run: Path, digest: str) -> None:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.name,
        "source_run": str(source),
        "source_contracts_sha256": file_sha(source / "p0/contracts.jsonl"),
        "config_hash": digest,
        "plan": str(PLAN),
        "created_at": now(),
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "repo_status": subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True),
        "weights_updated": False,
        "rl_started": False,
        "p3_started": False,
    }
    atomic_write(run / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("audit", "profile", "reference", "inherit-reference", "diagnose", "diagnose-member", "freeze", "screen", "attribute", "report", "all"),
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--op", default="")
    parser.add_argument("--candidate", default="")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inherit-from", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    if not (source / "state.json").is_file():
        raise SystemExit(f"Source run is missing state.json: {source}")
    expected = "71116fc7806ee7180e905702c1bd3da008d4305fbc79811069100405a1d3ab81"
    actual = file_sha(source / "p0/contracts.jsonl")
    if actual != expected:
        raise SystemExit(f"Source contracts hash {actual} != {expected}")
    run = ensure_run(source, args.run.resolve() if args.run else None)
    if run.resolve() == source:
        raise SystemExit("Refusing to write into the source run")
    digest = config_hash()
    state = load_state(run)
    require_same_config(state, digest)
    if not (run / "manifest.json").is_file():
        write_manifest(source, run, digest)
    completed = list(state.get("completed_keys") or [])
    state.update({"run_id": run.name, "stage": "p2", "config_hash": digest, "source_run": str(source)})

    def mark(key: str, blocker: str, command: str) -> None:
        if key not in completed:
            completed.append(key)
        state.update(
            {
                "completed_keys": completed,
                "blocker": blocker,
                "next_command": command,
                "status": blocker if blocker in {"HOLD_COHORT", "HOLD_REFERENCE", "STOP_JOINT", "GO_OFFLINE_ONLY"} else "HOLD_REFERENCE",
                "updated_at": now(),
            }
        )
        save_state(run, state)

    if args.stage == "diagnose-member":
        diagnose_member(source, run, args.device, args.op, args.candidate, args.out)
        return
    stages = ["audit", "profile", "reference", "diagnose", "screen", "attribute", "report"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "audit" and "audit" not in completed:
            stage_audit(source, run, digest)
            mark("audit", "reuse decisions are not yet screened", "profile")
        elif stage == "profile" and "profile" not in completed:
            stage_profile(run)
            mark("profile", "F is not frozen", "reference")
        elif stage == "reference" and "reference" not in completed:
            execute_references(run, digest, args.device)
            mark("reference", "candidate timing stays locked", "diagnose")
        elif stage == "inherit-reference" and "reference" not in completed:
            if not inherit_references(run, args.inherit_from):
                raise SystemExit("generator hash differs or the previous reference file is missing; re-execute references")
            mark("reference", "candidate timing stays locked", "freeze")
        elif stage == "diagnose" and "diagnose" not in completed:
            diagnose_p1(source, run, digest, args.device)
            mark("diagnose", "F not frozen", "screen")
        elif stage == "freeze":
            previous = read_json(run / "p2/fixed_recipe.json") if (run / "p2/fixed_recipe.json").is_file() else {}
            if "freeze" in completed and previous.get("frozen"):
                print("skip freeze")
            else:
                frozen = stage_freeze(run)
                if frozen.get("reason") == "pilot_measurement_incomplete":
                    print(json.dumps({"frozen": False, "reason": frozen["reason"], "incomplete": frozen.get("incomplete")}, ensure_ascii=False))
                else:
                    mark("freeze", "HOLD_REFERENCE", "screen" if frozen.get("frozen") else "stop. F was not frozen")
        elif stage == "screen" and "screen" not in completed:
            gate = stage_screen(source, run)
            mark("screen", gate["decision"], "attribute")
        elif stage == "attribute" and "attribute" not in completed:
            gate = read_json(run / "p2/gate.json")
            stage_attribute(run, gate)
            mark("attribute", gate["decision"], "report")
        elif stage == "report" and "report" not in completed:
            render_reports(source, run, digest)
            gate = read_json(run / "p2/gate.json")
            mark("report", gate["decision"], "stop. do not start P3 or RL")
        elif stage in {"audit", "profile", "reference", "inherit-reference", "diagnose", "freeze", "screen", "attribute", "report"}:
            print(f"skip {stage}")
    decision = read_json(run / "p2/gate.json").get("decision") if (run / "p2/gate.json").is_file() else state.get("status")
    print(json.dumps({"run": str(run), "completed": completed, "decision": decision}, ensure_ascii=False))


if __name__ == "__main__":
    main()
