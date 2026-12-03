"""Check a rendered T2a batch: count, arm set, within-task order, unique hashes, C-hide."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from first_pass import LATENCY_FIELD, hide_latencies


def main():
    requests = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    packs = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    expected = {"B", "C", "C-hide"}
    if len(requests) != 36:
        raise SystemExit(f"expected 36 requests, found {len(requests)}")
    hashes = []
    groups = {}
    for item in requests:
        if item["arm"] not in expected:
            raise SystemExit(f"unexpected arm {item['arm']}")
        body = json.dumps(item["payload"], ensure_ascii=False, sort_keys=True).encode()
        hashes.append(hashlib.sha256(body).hexdigest())
        groups.setdefault((item["task"], item["payload"]["seed"]), []).append(item["arm"])
        user = item["payload"]["messages"][1]["content"]
        if item["arm"] == "C-hide":
            if LATENCY_FIELD.search(user) or "fastest" in user.lower():
                raise SystemExit("C-hide still has a latency clue")
            if hide_latencies(packs["evidence"]["C"]) not in user:
                raise SystemExit("C-hide text is not C with latencies withheld")
        if item["arm"] in ("B", "C") and packs["evidence"][item["arm"]] not in user:
            raise SystemExit(f"{item['arm']} evidence missing")
    if len(set(hashes)) != 36:
        raise SystemExit("payload hashes are not unique")
    if len(groups) != 12:
        raise SystemExit(f"expected 12 task-seed groups, found {len(groups)}")
    orders = []
    for key, order in groups.items():
        if sorted(order) != ["B", "C", "C-hide"]:
            raise SystemExit(f"{key} arm set is {order}")
        orders.append(order)
    b_len = len(packs["evidence"]["B"])
    c_len = len(packs["evidence"]["C"])
    gap = abs(b_len - c_len) / max(b_len, c_len)
    print(json.dumps({
        "requests": 36,
        "unique_hashes": 36,
        "groups": 12,
        "distinct_orders": len(set(map(tuple, orders))),
        "orders": {f"{k[0]}:{k[1]}": v for k, v in groups.items()},
        "B_chars": b_len,
        "C_chars": c_len,
        "BC_char_gap": gap,
        "C_hide_latency_fields_removed": LATENCY_FIELD.subn("", packs["evidence"]["C"])[1],
    }, indent=2))
    if gap > 0.02:
        raise SystemExit("B/C character gap exceeds 2%")


if __name__ == "__main__":
    main()
