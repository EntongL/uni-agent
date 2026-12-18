"""Build a trainer parquet from the locked v4 contracts and the level-1 rows.

Rows that already exist in the local-sandbox level-1 parquet are copied.
A training-side operator that is only in the benchmark tree is filled from
that source file, using one existing row as the schema template. Hidden
evaluation pools are not read.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")
LEVEL1 = Path("/mnt/model/lientong/v4_runs/smoke_data/kernelbench_level1_local_sandbox.parquet")


def load_contracts(path: Path, role: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [row for row in rows if row["role"] == role]
    if not selected:
        raise ValueError(f"No contracts with role {role}")
    return selected


def instance_id(contract: dict) -> str:
    return contract["op_id"].removesuffix(".py")


def build_rows(contracts: list[dict], source: Path) -> tuple[list[dict], pa.Schema]:
    table = pq.read_table(source)
    by_id = {}
    for row in table.to_pylist():
        by_id[row["extra_info"]["instance_id"]] = row
    if not by_id:
        raise ValueError(f"No rows in {source}")
    template = next(iter(by_id.values()))
    built = []
    for index, contract in enumerate(contracts):
        ident = instance_id(contract)
        if ident in by_id:
            row = copy.deepcopy(by_id[ident])
        else:
            source_file = BENCH / contract["op_id"]
            if not source_file.is_file():
                raise FileNotFoundError(f"Training-side operator is not in the level-1 parquet or the bench tree: {contract['op_id']}")
            row = _row_from_source(template, source_file, ident)
        row["extra_info"]["index"] = index
        row["extra_info"]["split"] = "train"
        built.append(row)
    return built, table.schema


def _row_from_source(template: dict, source_file: Path, ident: str) -> dict:
    row = copy.deepcopy(template)
    source_text = source_file.read_text(encoding="utf-8")
    relpath = f"benchmark-KernelBench/{source_file.parent.name}/{source_file.name}"
    row["reward_model"]["ground_truth"] = source_text
    row["extra_info"]["instance_id"] = ident
    metadata = row["extra_info"]["tools_kwargs"]["task"]["metadata"]
    old_relpath = metadata.get("operator_relpath")
    metadata["instance_id"] = ident
    metadata["operator_relpath"] = relpath
    metadata["operator_src"] = source_text
    metadata["filename"] = source_file.name
    metadata["kernelbench_level"] = source_file.parent.name
    metadata["level"] = source_file.parent.name
    metadata["op_name"] = source_file.stem.split("_", 1)[-1]
    prompt = row["prompt"][0]["content"]
    if old_relpath and old_relpath in prompt:
        row["prompt"][0]["content"] = prompt.replace(old_relpath, relpath)
    else:
        row["prompt"][0]["content"] = (
            f"生成 Triton-Ascend 框架的算子，算子描述文件为 {relpath}。\n"
            "请严格按当前项目 CLAUDE.md（triton-op-generator）Phase 0–6 执行。\n"
        )
    sandbox = row["extra_info"]["tools_kwargs"]["task"].get("sandbox")
    if isinstance(sandbox, dict):
        sandbox.clear()
        sandbox["provider"] = "local"
    return row


def write_table(rows: list[dict], schema: pa.Schema, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contracts", type=Path, required=True)
    parser.add_argument("--role", choices=("pilot", "screen"), required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    contracts = load_contracts(args.contracts, args.role)
    rows, schema = build_rows(contracts, LEVEL1)
    write_table(rows, schema, args.target)
    print(json.dumps({"role": args.role, "rows": [instance_id(row) for row in contracts], "target": str(args.target)}))


if __name__ == "__main__":
    main()
