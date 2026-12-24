"""Parent/child paired measurement entry for Q2.

A-segment default is dry-run. The script refuses to occupy NPU or execute
candidate code unless a later B-segment authorization is present.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from experiments.edit_credit.io_util import utc_now, write_json
from experiments.edit_credit.score_edits import score_edit

EDIT = Path(__file__).resolve().parent


def dry_measure(record: dict, *, delta: float = 0.0) -> dict:
    scored = score_edit(record, delta=delta)
    return {
        "created_utc": utc_now(),
        "mode": "parent_child_paired",
        "interleave": ["reference", "parent", "child"],
        "npu_used": False,
        "candidate_code_executed": False,
        "record_id": record.get("edit_id"),
        "score": scored,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--out", type=Path, default=EDIT / "q2/dry_measure.json")
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--allow-npu", action="store_true")
    args = parser.parse_args()
    if args.allow_npu:
        raise SystemExit("B-segment authorization table is empty. Refusing to occupy NPU.")
    if os.environ.get("V5_Q2_MEASURE") == "1":
        raise SystemExit("A-segment refuses live measurement.")
    record = {}
    if args.record:
        record = json.loads(args.record.read_text(encoding="utf-8"))
    payload = dry_measure(record, delta=args.delta)
    write_json(args.out, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
