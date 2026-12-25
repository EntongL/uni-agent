"""Read the B-segment authorization table in the v5 plan.

Each segment is checked on its own row. A row counts only when device ids, the
card-hour cap and the approver are all filled in.
"""

from __future__ import annotations

import re
from pathlib import Path

PLAN = Path(__file__).resolve().parents[2] / "ascend_dsl_evolution_exp_plan_v5.md"
SEGMENTS = ("B1", "B2 第一批", "B2 第二批", "B3", "小试")


def parse_devices(cell: str) -> set[int]:
    """Accept ``3``, ``npu:3``, ``0,1`` and ``0-15``."""
    devices: set[int] = set()
    for part in re.split(r"[,，、\s]+", cell.lower().replace("npu:", "")):
        span = re.fullmatch(r"(\d+)\s*[-~–]\s*(\d+)", part)
        if span:
            devices.update(range(int(span.group(1)), int(span.group(2)) + 1))
        elif part.isdigit():
            devices.add(int(part))
    return devices


def read_table(text: str | None = None) -> dict[str, dict]:
    text = PLAN.read_text(encoding="utf-8") if text is None else text
    table = {}
    for line in text.splitlines():
        body = line.lstrip("> \t")
        if not body.startswith("|"):
            continue
        cells = [cell.strip() for cell in body.strip().strip("|").split("|")]
        if len(cells) != 5 or cells[0] not in SEGMENTS or cells[0] in table:
            continue
        hours = re.search(r"\d+(?:\.\d+)?", cells[2])
        table[cells[0]] = {
            "devices": parse_devices(cells[1]),
            "max_card_hours": float(hours.group()) if hours else None,
            "approver": cells[4],
        }
    return table


def is_authorized(segment: str, text: str | None = None) -> bool:
    row = read_table(text).get(segment)
    return bool(row and row["devices"] and row["max_card_hours"] and row["approver"])


def require(segment: str, device: str | None = None, text: str | None = None) -> dict:
    """Return the row, or stop with the exact cell that is missing."""
    row = read_table(text).get(segment)
    if row is None:
        raise SystemExit(f"authorization table has no row for {segment}")
    missing = [name for name in ("devices", "max_card_hours", "approver") if not row[name]]
    if missing:
        raise SystemExit(f"segment {segment} is not authorized; empty cells: {', '.join(missing)}")
    if device is not None and int(device.split(":")[-1]) not in row["devices"]:
        raise SystemExit(f"{device} is not in the devices authorized for {segment}: {sorted(row['devices'])}")
    return row
