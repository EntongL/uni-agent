"""Snapshot kernel_code.py before each saved verification.

Writes only to an agent-unreadable export directory. Does not execute candidate
code and does not change agent-visible files.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from experiments.edit_credit.io_util import sha256_file, write_json


def snapshot_before_verify(
    *,
    kernel_path: Path,
    export_dir: Path,
    verify_index: int,
    attempt_path: Path | None = None,
) -> dict:
    export_dir.mkdir(parents=True, exist_ok=True)
    dest = export_dir / f"verify-{verify_index:03d}.kernel_code.py"
    if not kernel_path.exists():
        row = {
            "verify_index": verify_index,
            "kernel_present": False,
            "code_hash": None,
            "export_path": None,
            "attempt_path": str(attempt_path) if attempt_path else None,
        }
        write_json(export_dir / f"verify-{verify_index:03d}.json", row)
        return row
    shutil.copy2(kernel_path, dest)
    digest = sha256_file(dest)
    attempt_dest = None
    if attempt_path is not None and attempt_path.exists():
        attempt_dest = export_dir / f"verify-{verify_index:03d}.attempt.json"
        shutil.copy2(attempt_path, attempt_dest)
    row = {
        "verify_index": verify_index,
        "kernel_present": True,
        "code_hash": digest,
        "export_path": str(dest),
        "attempt_path": str(attempt_dest) if attempt_dest else None,
        "source_kernel": str(kernel_path),
    }
    write_json(export_dir / f"verify-{verify_index:03d}.json", row)
    manifest = export_dir / "manifest.jsonl"
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def export_order(export_dir: Path) -> list[int]:
    rows = []
    for path in sorted(export_dir.glob("verify-*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(int(payload["verify_index"]))
    return rows
