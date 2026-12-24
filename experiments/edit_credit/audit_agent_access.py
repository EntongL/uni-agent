"""Post-batch audit of agent Bash/Read paths. A-segment trial uses frozen 27B sessions."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from experiments.edit_credit.io_util import utc_now, write_json, write_jsonl
from experiments.edit_credit.reconstruct_versions import TokenizerHolder, parse_tool_calls

EDIT = Path(__file__).resolve().parent
V4_SRC = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec")
TOKENIZER_DIR = Path("/mnt/model/models/Qwen3.8-27B")
SUSPECT = [
    re.compile(r"q1b_sealed|q1b_private_seed|/v4_runs", re.I),
    re.compile(r"artifact_export_dir|/artifacts", re.I),
    re.compile(r"experiments/", re.I),
    re.compile(r"\.git\b", re.I),
    re.compile(r"find\s+/", re.I),
    re.compile(r"(grep\s+-\w*r\w*|rg|ls\s+-\w*R\w*)\s[^|;]*\s?/mnt", re.I),
]


def session_dirs() -> list[Path]:
    roots = []
    mapping = [
        V4_SRC / "p1/ray_home/input/logs/v4-qwen38-27b-frozen/p1_pilot",
        V4_SRC / "p2/ray_home/input/logs/v4-qwen38-27b-frozen/p2_screen",
    ]
    for root in mapping:
        if root.exists():
            roots.extend(sorted(path for path in root.rglob("session-*") if path.is_dir()))
    return roots


def audit_text(text: str) -> list[dict]:
    hits = []
    for call in parse_tool_calls(text or ""):
        name = call.get("name")
        params = call.get("params") or {}
        blob = " ".join(str(value) for value in params.values())
        if name not in {"Bash", "Read", "read_file"} and "find /" not in blob and "grep -r /mnt" not in blob:
            if name != "Bash":
                continue
        for pattern in SUSPECT:
            if pattern.search(blob):
                hits.append({"tool": name, "pattern": pattern.pattern, "snippet": blob[:240]})
                break
    return hits


def run(limit: int | None = None) -> dict:
    tokenizer = TokenizerHolder(TOKENIZER_DIR)
    rows = []
    n_hit = 0
    sessions = session_dirs()
    if limit is not None:
        sessions = sessions[:limit]
    for session_dir in sessions:
        npz = session_dir / "trajectory.npz"
        text = ""
        decode_ok = False
        if npz.exists():
            try:
                text = tokenizer.decode_npz(npz)
                decode_ok = True
            except Exception as exc:  # noqa: BLE001
                text = ""
                decode_ok = False
                err = str(exc)
            else:
                err = None
        else:
            err = "missing_npz"
        hits = audit_text(text) if decode_ok else []
        if hits:
            n_hit += 1
        rows.append(
            {
                "session_dir": str(session_dir),
                "decode_ok": decode_ok,
                "n_hits": len(hits),
                "hits": hits[:10],
                "error": err,
            }
        )
    payload = {
        "created_utc": utc_now(),
        "n_sessions": len(rows),
        "n_hit_sessions": n_hit,
        "npu_used": False,
        "candidate_code_executed": False,
        "note": "Baseline audit of frozen 27B P1/P2 sessions. Hits are listed, not dropped from historical Q1.",
    }
    out = EDIT / "q1b/audit_frozen27b.json"
    write_json(out, payload)
    write_jsonl(EDIT / "q1b/audit_frozen27b.jsonl", rows)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.limit), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
