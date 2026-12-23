"""Copy already-saved V4 / V4.5 tables into the research export directory.

This program is read-only on the source runs. It does not launch kernels,
generate candidates, or rewrite gate.json. Missing named tables stay missing;
session JSON is exported as the original saved evidence, and any reconstructed
jsonl is labeled derived.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPORT = REPO / "experiments/verification_budget/reports/v45_export"
SRC = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec")
AUD = Path("/mnt/model/lientong/v4_runs/v4_p2audit_20261218T090130Z_0a33571")
ZRUN = Path("/mnt/model/lientong/v4_runs/v45_z_20261222T093720Z")
GATE_SHA = "b2af6d3d5b503d118aeabcf99bccdffd0e53a46071bbb92d68cb3787d19eb300"
PRIORITY_OPS = (
    "level2/1_Square_matrix_multiplication_.py",
    "level1/9_LogSoftmax.py",
    "level2/4_Matrix_vector_multiplication_.py",
    "level1/4_Sigmoid.py",
    "level1/28_MSELoss.py",
    "level1/29_HuberLoss.py",
    "level2/10_CrossEntropyLoss.py",
    "level1/11_L1Norm_.py",
    "level1/2_ReLU.py",
)
SECRET_MARKERS = ("BEGIN PRIVATE KEY", "BEGIN RSA PRIVATE", "AWS_SECRET_ACCESS_KEY")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int | None:
    if path.suffix == ".gz":
        opener = gzip.open
    else:
        opener = open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return None


def csv_fields(path: Path) -> list[str] | None:
    target = path
    if path.suffix == ".gz":
        return None
    if path.suffix != ".csv":
        return None
    with path.open(encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration:
            return []


def jsonl_fields(path: Path) -> list[str] | None:
    opener = gzip.open if path.suffix == ".gz" else open
    name = path.name[:-3] if path.suffix == ".gz" else path.name
    if not name.endswith(".jsonl"):
        return None
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                obj = json.loads(line)
                return sorted(obj) if isinstance(obj, dict) else None
    return []


def looks_secret(path: Path) -> bool:
    if path.suffix in {".gz", ".parquet"}:
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return any(marker in text for marker in SECRET_MARKERS)


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def gzip_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as incoming, gzip.open(dst, "wb", compresslevel=9) as outgoing:
        shutil.copyfileobj(incoming, outgoing)


def record_entry(
    entries: list[dict],
    *,
    src: Path,
    dst: Path,
    priority: str,
    kind: str,
    original: bool,
    note: str = "",
    compressed_from: str | None = None,
) -> None:
    rel = dst.relative_to(EXPORT).as_posix()
    item = {
        "src": str(src),
        "export_relpath": rel,
        "sha256": sha256_file(dst),
        "bytes": dst.stat().st_size,
        "lines": count_lines(dst),
        "fields": csv_fields(dst) or jsonl_fields(dst),
        "priority": priority,
        "kind": kind,
        "original": original,
        "redaction": "no secrets copied; model weights and full tool traces omitted",
        "note": note,
    }
    if compressed_from:
        item["compressed_from"] = compressed_from
        item["compression"] = "gzip"
    entries.append(item)


def export_plain(entries: list[dict], src: Path, rel: str, priority: str, kind: str, note: str = "") -> None:
    if not src.is_file():
        return
    if looks_secret(src):
        raise RuntimeError(f"refusing to export possible secret file: {src}")
    dst = EXPORT / rel
    copy_file(src, dst)
    record_entry(entries, src=src, dst=dst, priority=priority, kind=kind, original=True, note=note)


def export_gzip(entries: list[dict], src: Path, rel: str, priority: str, kind: str, note: str = "") -> None:
    if not src.is_file():
        return
    dst = EXPORT / rel
    gzip_file(src, dst)
    record_entry(
        entries,
        src=src,
        dst=dst,
        priority=priority,
        kind=kind,
        original=True,
        note=note,
        compressed_from=src.name,
    )


def derive_from_sessions(entries: list[dict]) -> dict:
    sessions = AUD / "p2/sessions"
    cases_path = EXPORT / "derived/cases_from_sessions.jsonl"
    blocks_path = EXPORT / "derived/blocks_from_sessions.jsonl"
    costs_path = EXPORT / "derived/costs_from_sessions.jsonl"
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    n_cases = n_blocks = n_costs = 0
    missing_sessions = []
    with cases_path.open("w", encoding="utf-8") as cases, blocks_path.open(
        "w", encoding="utf-8"
    ) as blocks, costs_path.open("w", encoding="utf-8") as costs:
        for folder in sorted(sessions.iterdir()):
            if not folder.is_dir():
                continue
            wrote = False
            for session in ("A", "B"):
                path = folder / f"{session}.json"
                if not path.is_file():
                    continue
                wrote = True
                payload = json.loads(path.read_text(encoding="utf-8"))
                members = payload.get("members") or []
                raw_blocks = payload.get("raw_blocks") or {}
                for member in members:
                    status = member.get("status") or {}
                    for input_id, state in status.items():
                        cases.write(
                            json.dumps(
                                {
                                    "derived": True,
                                    "source": str(path),
                                    "op_id": payload.get("op_id"),
                                    "group_id": payload.get("group_id"),
                                    "session": payload.get("session"),
                                    "device": payload.get("device"),
                                    "candidate_id": member.get("candidate_id"),
                                    "session_index": member.get("session_index"),
                                    "input_id": input_id,
                                    "status": state,
                                    "max_error": (member.get("max_error") or {}).get(input_id)
                                    if isinstance(member.get("max_error"), dict)
                                    else member.get("max_error"),
                                    "detail": (member.get("detail") or {}).get(input_id)
                                    if isinstance(member.get("detail"), dict)
                                    else member.get("detail"),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        n_cases += 1
                for input_id, rows in raw_blocks.items():
                    for block in rows:
                        blocks.write(
                            json.dumps(
                                {
                                    "derived": True,
                                    "source": str(path),
                                    "op_id": payload.get("op_id"),
                                    "group_id": payload.get("group_id"),
                                    "session": payload.get("session"),
                                    "device": payload.get("device"),
                                    "input_id": input_id,
                                    "block_id": block.get("block_id"),
                                    "order": block.get("order"),
                                    "samples": block.get("samples"),
                                    "medians_ns": block.get("medians_ns"),
                                    "occupied_s": block.get("occupied_s"),
                                    "members": [item.get("candidate_id") for item in members],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        n_blocks += 1
                        costs.write(
                            json.dumps(
                                {
                                    "derived": True,
                                    "source": str(path),
                                    "op_id": payload.get("op_id"),
                                    "session": payload.get("session"),
                                    "device": payload.get("device"),
                                    "phase": "paired_block",
                                    "input_id": input_id,
                                    "block_id": block.get("block_id"),
                                    "occupied_s": block.get("occupied_s"),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        n_costs += 1
                for phase in ("compile_s", "check_s", "block_s"):
                    value = payload.get(phase)
                    costs.write(
                        json.dumps(
                            {
                                "derived": True,
                                "source": str(path),
                                "op_id": payload.get("op_id"),
                                "session": payload.get("session"),
                                "device": payload.get("device"),
                                "phase": phase,
                                "occupied_s": value,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    n_costs += 1
            if not wrote:
                missing_sessions.append(folder.name)
    for path, kind, rows in (
        (cases_path, "derived_cases", n_cases),
        (blocks_path, "derived_blocks", n_blocks),
        (costs_path, "derived_costs", n_costs),
    ):
        record_entry(
            entries,
            src=sessions,
            dst=path,
            priority="P0" if kind != "derived_costs" else "P1",
            kind=kind,
            original=False,
            note=f"reconstructed from saved session JSON; not the never-written named table; rows={rows}",
        )
    return {"cases": n_cases, "blocks": n_blocks, "costs": n_costs, "sessions_without_json": missing_sessions}


def consistency() -> dict:
    attr_path = ZRUN / "z/operator_attribution.csv"
    rows = list(csv.DictReader(attr_path.open(encoding="utf-8")))
    decidable = [row for row in rows if row["v4_state"] == "ok"]
    unresolved = [row for row in rows if row["v4_state"] == "unresolved"]
    dense_zero = [row for row in decidable if row["dense_zero_A"] == "True"]
    dense_nonzero = [row for row in decidable if row["dense_zero_A"] == "False"]
    both_pass = [
        row
        for row in decidable
        if row["production_class"] in {"both_pass_different", "both_pass_saturated"}
    ]
    both_pass_dense_zero = [row for row in both_pass if row["dense_zero_A"] == "True"]
    per_shape = list(csv.DictReader((ZRUN / "z/per_shape.csv").open(encoding="utf-8")))
    per_shape_ops = sorted({row["op_id"] for row in per_shape})
    sessions = {"A": 0, "B": 0}
    for row in per_shape:
        sessions[row["session"]] = sessions.get(row["session"], 0) + 1
    observed = {
        "n": len(rows),
        "decidable": len(decidable),
        "dense_zero": len(dense_zero),
        "dense_nonzero": len(dense_nonzero),
        "unresolved": len(unresolved),
        "production_both_pass_decidable": len(both_pass),
        "production_both_pass_dense_zero": len(both_pass_dense_zero),
        "per_shape_ops": len(per_shape_ops),
        "per_shape_rows": len(per_shape),
        "per_shape_sessions": sessions,
        "dense_zero_including_unresolved_min": sum(1 for row in rows if row["dense_zero_A"] == "True"),
    }
    expected = {
        "n": 24,
        "decidable": 17,
        "dense_zero": 11,
        "dense_nonzero": 6,
        "unresolved": 7,
        "production_both_pass_dense_zero": 8,
    }
    mismatches = {
        key: {"expected": expected[key], "observed": observed[key]}
        for key in expected
        if observed[key] != expected[key]
    }
    gate = json.loads((AUD / "p2/gate.json").read_text(encoding="utf-8"))
    return {
        "expected": expected,
        "observed": observed,
        "mismatches": mismatches,
        "gate_decision": gate.get("decision"),
        "gate_sha256": sha256_file(AUD / "p2/gate.json"),
        "gate_unchanged": sha256_file(AUD / "p2/gate.json") == GATE_SHA,
        "matrix_vector_note": "main group only in attribution; extra training group stays listed separately in source episodes",
        "per_shape_missing_ops": [
            row["op_id"]
            for row in rows
            if row["op_id"] not in per_shape_ops
        ],
    }


def copy_priority_sources(entries: list[dict]) -> None:
    artifacts = SRC / "p2/artifacts"
    for op_id in PRIORITY_OPS:
        folder_name = op_id.replace("/", "_").replace(".py", "").rstrip("_")
        folder = artifacts / folder_name
        if not folder.is_dir():
            continue
        for member in sorted(folder.iterdir()):
            if not member.is_dir():
                continue
            for name in ("output/kernel_code.py", "reference.py", "INSTRUCTIONS.md", "final-eval/result.json"):
                src = member / name
                if src.is_file():
                    rel = f"sources/{folder.name}/{member.name}/{name.replace('/', '_')}"
                    export_plain(
                        entries,
                        src,
                        rel,
                        "P1",
                        "candidate_or_reference_source",
                        note="priority operator source or production eval; tool traces omitted",
                    )


def main() -> None:
    if EXPORT.exists():
        for child in EXPORT.iterdir():
            if child.name in {"manifest.json", "missing.md"}:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    EXPORT.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []

    p0_files = [
        (ZRUN / "z/per_shape.csv", "v45_z_20261222T093720Z/z/per_shape.csv", "Z per-shape table"),
        (ZRUN / "z/threshold_sweep.csv", "v45_z_20261222T093720Z/z/threshold_sweep.csv", "Z threshold sweep"),
        (SRC / "p0/contracts.jsonl", "v4_20261216T061828Z_b875eec/p0/contracts.jsonl", "source contracts"),
        (AUD / "p0/contracts.jsonl", "v4_p2audit_20261218T090130Z_0a33571/p0/contracts.jsonl", "audit contracts"),
        (SRC / "p2/trainer_advantages.json", "v4_20261216T061828Z_b875eec/p2/trainer_advantages.json", "production advantages"),
        (AUD / "p2/candidates.jsonl", "v4_p2audit_20261218T090130Z_0a33571/p2/candidates.jsonl", "candidate index"),
        (AUD / "p2/groups.jsonl", "v4_p2audit_20261218T090130Z_0a33571/p2/groups.jsonl", "group index"),
        (AUD / "p2/reference_cases.jsonl", "v4_p2audit_20261218T090130Z_0a33571/p2/reference_cases.jsonl", "reference cases; named cases.jsonl never written"),
        (SRC / "p2/screen.jsonl", "v4_20261216T061828Z_b875eec/p2/screen.jsonl", "source screen"),
        (AUD / "p2/screen.jsonl", "v4_p2audit_20261218T090130Z_0a33571/p2/screen.jsonl", "audit screen"),
        (SRC / "p0/pools.csv", "v4_20261216T061828Z_b875eec/p0/pools.csv", "pool table"),
        (SRC / "p2/task_config.yaml", "v4_20261216T061828Z_b875eec/p2/task_config.yaml", "generation and decoy prompt"),
        (AUD / "p2/gate.json", "v4_p2audit_20261218T090130Z_0a33571/p2/gate.json", "V4 HOLD_REFERENCE"),
        (SRC / "p2/gate.json", "v4_20261216T061828Z_b875eec/p2/gate.json", "source gate"),
    ]
    for src, rel, note in p0_files:
        export_plain(entries, src, rel, "P0", "original_table", note)

    p1_files = [
        (AUD / "p2/reference_costs.jsonl", "v4_p2audit_20261218T090130Z_0a33571/p2/reference_costs.jsonl", "reference-only costs; named costs.jsonl never written"),
        (SRC / "p1/timing.json", "v4_20261216T061828Z_b875eec/p1/timing.json", "P1 timing including Swish A/A raw blocks"),
        (AUD / "p2/fixed_recipe.json", "v4_p2audit_20261218T090130Z_0a33571/p2/fixed_recipe.json", "frozen F recipe"),
        (AUD / "p1/fixed_recipe.json", "v4_p2audit_20261218T090130Z_0a33571/p1/fixed_recipe.json", "P1 freeze"),
        (AUD / "p1/fixed_compare.csv", "v4_p2audit_20261218T090130Z_0a33571/p1/fixed_compare.csv", "P1 compare"),
        (AUD / "p2/group_profile.csv", "v4_p2audit_20261218T090130Z_0a33571/p2/group_profile.csv", "group profile"),
        (AUD / "p2/ablations.csv", "v4_p2audit_20261218T090130Z_0a33571/p2/ablations.csv", "ablations"),
        (AUD / "p2/action_value.csv", "v4_p2audit_20261218T090130Z_0a33571/p2/action_value.csv", "action value"),
        (AUD / "p2/causes.csv", "v4_p2audit_20261218T090130Z_0a33571/p2/causes.csv", "causes"),
        (AUD / "p2/reuse.csv", "v4_p2audit_20261218T090130Z_0a33571/p2/reuse.csv", "reuse"),
        (AUD / "p2/audit_summary.json", "v4_p2audit_20261218T090130Z_0a33571/p2/audit_summary.json", "audit summary"),
        (AUD / "p2/profile_summary.json", "v4_p2audit_20261218T090130Z_0a33571/p2/profile_summary.json", "profile summary"),
        (AUD / "p2/replay_check.json", "v4_p2audit_20261218T090130Z_0a33571/p2/replay_check.json", "replay check"),
        (AUD / "p2/reference_summary.json", "v4_p2audit_20261218T090130Z_0a33571/p2/reference_summary.json", "reference summary"),
        (AUD / "p2/orphans.jsonl", "v4_p2audit_20261218T090130Z_0a33571/p2/orphans.jsonl", "orphan rows"),
        (AUD / "p2/recollection_plan.json", "v4_p2audit_20261218T090130Z_0a33571/p2/recollection_plan.json", "recollection not started"),
        (ZRUN / "z/inventory.json", "v45_z_20261222T093720Z/z/inventory.json", "Z inventory"),
        (ZRUN / "z/operator_attribution.csv", "v45_z_20261222T093720Z/z/operator_attribution.csv", "24-op attribution"),
        (ZRUN / "z/unresolved.csv", "v45_z_20261222T093720Z/z/unresolved.csv", "unresolved"),
        (ZRUN / "z/evidence_index.json", "v45_z_20261222T093720Z/z/evidence_index.json", "evidence index"),
        (ZRUN / "z/attribute_summary.json", "v45_z_20261222T093720Z/z/attribute_summary.json", "attribute summary"),
        (ZRUN / "z/shape_coverage.csv", "v45_z_20261222T093720Z/z/shape_coverage.csv", "shape coverage"),
        (ZRUN / "z/sensitivity_summary.json", "v45_z_20261222T093720Z/z/sensitivity_summary.json", "sensitivity"),
        (SRC / "p2/causes.csv", "v4_20261216T061828Z_b875eec/p2/causes.csv", "source causes"),
        (SRC / "p1/trainer_advantages.json", "v4_20261216T061828Z_b875eec/p1/trainer_advantages.json", "P1 advantages"),
        (AUD / "manifest.json", "v4_p2audit_20261218T090130Z_0a33571/manifest.json", "audit manifest"),
        (SRC / "p0/exclusions.jsonl", "v4_20261216T061828Z_b875eec/p0/exclusions.jsonl", "exclusions"),
        (SRC / "p0/runtime.json", "v4_20261216T061828Z_b875eec/p0/runtime.json", "runtime"),
    ]
    for src, rel, note in p1_files:
        export_plain(entries, src, rel, "P1", "original_table", note)

    ops_dir = ZRUN / "z/ops"
    for path in sorted(ops_dir.iterdir()):
        if path.is_file():
            export_plain(
                entries,
                path,
                f"v45_z_20261222T093720Z/z/ops/{path.name}",
                "P1",
                "per_op_evidence",
            )

    sessions = AUD / "p2/sessions"
    for folder in sorted(sessions.iterdir()):
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix == ".json":
                export_gzip(
                    entries,
                    path,
                    f"v4_p2audit_20261218T090130Z_0a33571/p2/sessions/{folder.name}/{path.name}.gz",
                    "P0",
                    "session_raw_blocks",
                    note="original session JSON; gzip lossless",
                )
            elif path.suffix == ".log":
                export_plain(
                    entries,
                    path,
                    f"v4_p2audit_20261218T090130Z_0a33571/p2/sessions/{folder.name}/{path.name}",
                    "P1",
                    "facility_failure_log",
                    note="kept as facility-failure evidence; not a candidate rerun",
                )

    copy_priority_sources(entries)
    derived = derive_from_sessions(entries)
    for name in ("cases_from_sessions.jsonl", "blocks_from_sessions.jsonl", "costs_from_sessions.jsonl"):
        plain = EXPORT / "derived" / name
        gz = EXPORT / "derived" / f"{name}.gz"
        gzip_file(plain, gz)
        record_entry(
            entries,
            src=plain,
            dst=gz,
            priority="P0" if "costs" not in name else "P1",
            kind="derived_gzip",
            original=False,
            note="gzip of derived jsonl reconstructed from session JSON",
            compressed_from=name,
        )
        plain.unlink()
    entries[:] = [
        item
        for item in entries
        if not (
            item["export_relpath"].startswith("derived/")
            and item["export_relpath"].endswith(".jsonl")
            and not item["export_relpath"].endswith(".jsonl.gz")
        )
    ]
    checks = consistency()
    missing = [
        {
            "item": "v4_p2audit_20261218T090130Z_0a33571/p2/cases.jsonl",
            "priority": "P0",
            "reason": "never written; substitute is reference_cases.jsonl plus derived/cases_from_sessions.jsonl.gz and original session JSON",
        },
        {
            "item": "v4_p2audit_20261218T090130Z_0a33571/p2/blocks.jsonl",
            "priority": "P0",
            "reason": "never written; substitute is gzip session JSON with raw_blocks and derived/blocks_from_sessions.jsonl.gz",
        },
        {
            "item": "v4_p2audit_20261218T090130Z_0a33571/p2/costs.jsonl",
            "priority": "P1",
            "reason": "never written; substitute is reference_costs.jsonl plus derived/costs_from_sessions.jsonl.gz",
        },
        {
            "item": "matched A/A for the 24 screening operators",
            "priority": "P1",
            "reason": "A/A exists only for the four pilot operators; screening A/A was not saved and was not recollected",
        },
        {
            "item": "original response_mask / loss_mask / token logprob",
            "priority": "P2",
            "reason": "not saved by the source run; not required for this export round",
        },
        {
            "item": "published-anchor candidate remeasurement for most screening ops",
            "priority": "P1",
            "reason": "anchors skipped by the memory gate were not remeasured; not recollected for export",
        },
        {
            "item": "session JSON for Mean, RMSNorm, Matmul_Dropout_Softmax",
            "priority": "P0",
            "reason": "facility failures left attempt logs only; no A.json/B.json",
        },
        {
            "item": "cumprod paired sessions",
            "priority": "P0",
            "reason": "source run had no complete training row / candidate pair",
        },
    ]
    manifest = {
        "schema_version": "v45.export.1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": "A_existing_data_export",
        "rerun_for_export": False,
        "source_runs": {"src": str(SRC), "audit": str(AUD), "z": str(ZRUN)},
        "export_root": str(EXPORT),
        "n_files": len(entries),
        "files": entries,
        "derived_counts": derived,
        "consistency": checks,
        "missing": missing,
        "v4_gate_decision": "HOLD_REFERENCE",
        "historical_s_decision": "HOLD",
        "historical_c_decision": "HOLD",
        "notes": [
            "Named cases.jsonl, blocks.jsonl and costs.jsonl were never written; they were not fabricated as original files.",
            "Derived jsonl files are labeled derived=true and point at the session JSON source.",
            "No experiment was rerun to fill gaps.",
            "gate.json was not modified.",
        ],
    }
    (EXPORT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    missing_md = [
        "# V4.5 已有数据回传缺口",
        "",
        "本轮按 `V45_data_export_request.md` 只读导出已有文件。没有为回传重跑实验，也没有改写 V4 `gate.json`。",
        "",
        "## 一致性核对",
        "",
        f"- 24 题 / 可判 {checks['observed']['decidable']} / Dense 零 {checks['observed']['dense_zero']} / Dense 非零 {checks['observed']['dense_nonzero']} / 未决 {checks['observed']['unresolved']}",
        f"- 生产双通过且可判中 Dense 零：{checks['observed']['production_both_pass_dense_zero']}（期望 8）",
        f"- 差异：{json.dumps(checks['mismatches'], ensure_ascii=False) if checks['mismatches'] else '无'}",
        f"- `per_shape.csv` 覆盖 {checks['observed']['per_shape_ops']} 题、{checks['observed']['per_shape_rows']} 行；缺会话表的题：{', '.join(checks['per_shape_missing_ops']) or '无'}",
        f"- gate SHA-256 保持 `{checks['gate_sha256']}`，判定 `{checks['gate_decision']}`",
        "",
        "## 原命名文件缺失",
        "",
        "| 优先级 | 缺失 | 原因与替代证据 |",
        "|---|---|---|",
    ]
    for item in missing:
        missing_md.append(f"| {item['priority']} | `{item['item']}` | {item['reason']} |")
    missing_md.extend(
        [
            "",
            "## 未导出内容",
            "",
            "- 模型权重、完整 Claude/工具轨迹、Ray 运行目录、环境变量和账号信息。",
            "- P2 `response_mask` 等训练反传材料，留待 V 阶段。",
            "",
            "完整文件清单、哈希和字段见同目录 `manifest.json`。",
            "",
        ]
    )
    (EXPORT / "missing.md").write_text("\n".join(missing_md), encoding="utf-8")
    print(json.dumps({"exported": len(entries), "consistency_mismatches": checks["mismatches"], "derived": derived}, ensure_ascii=False))


if __name__ == "__main__":
    main()
