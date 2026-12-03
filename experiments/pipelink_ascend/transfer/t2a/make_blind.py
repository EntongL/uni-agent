"""Copy sealed first drafts to blind ids. The map is separate from the copies."""
import hashlib
import json
import sys
from pathlib import Path


def main():
    jobs = Path(sys.argv[1])
    blind = Path(sys.argv[2])
    blind.mkdir(parents=True, exist_ok=False)
    rows = []
    for done_path in sorted(jobs.glob("*/done.json")):
        done = json.loads(done_path.read_text(encoding="utf-8"))
        code = (done_path.parent / "kernel_code.py").read_bytes()
        rows.append({
            "job": done_path.parent.name,
            "code_sha256": hashlib.sha256(code).hexdigest(),
            "protocol_ok": done.get("finish_reason") == "stop" and not done.get("empty") and not done.get("tool_calls"),
            "code": code,
        })
    rows.sort(key=lambda row: row["code_sha256"])
    mapping = []
    seen = {}
    for row in rows:
        if row["code_sha256"] not in seen:
            blind_id = f"b{len(seen) + 1:02d}"
            seen[row["code_sha256"]] = blind_id
            (blind / f"{blind_id}.py").write_bytes(row["code"])
        mapping.append({"blind_id": seen[row["code_sha256"]], "job": row["job"],
                        "code_sha256": row["code_sha256"], "protocol_ok": row["protocol_ok"]})
    (blind / "blind_map.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"{len(mapping)} drafts, {len(seen)} unique")


if __name__ == "__main__":
    main()
