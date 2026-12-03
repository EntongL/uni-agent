"""P1 collector entry point.

    python pilot.py plan --out RUN/p1 --seed 1701
    python pilot.py self-check
    python pilot.py smoke --run RUN/p1
    python pilot.py measure --run RUN/p1 --session discovery --order-seed 1702
    python pilot.py measure --run RUN/p1 --session replication --order-seed 1703
    python pilot.py analyze --run RUN/p1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from interaction.design import PLAN_SEED, build_manifest, self_check, sha256_file  # noqa: E402
from interaction.inputs import freeze_inputs  # noqa: E402


def cmd_plan(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args.seed)
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    freeze_inputs(out, manifest)
    hashes = {}
    for path in sorted((out / "inputs").glob("*.pt")):
        hashes[path.name] = sha256_file(path)
    (out / "input_hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    planned = [q["quartet_id"] for q in manifest["quartets"] if q["split"] != "smoke"]
    print(f"wrote {manifest_path}")
    print(f"manifest_hash {manifest['manifest_hash']}")
    print(f"planned quartets {len(planned)} cells {len(planned) * 4} smoke 2")


def cmd_self_check(_args: argparse.Namespace) -> None:
    self_check()
    print("self-check ok")


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 four-cell collector for Ascend conditional optimization")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="freeze the 21 quartets, cells, inputs, and hashes")
    plan.add_argument("--out", required=True)
    plan.add_argument("--seed", type=int, required=True)
    plan.set_defaults(func=cmd_plan)

    check = sub.add_parser("self-check", help="run classifier fixtures and schedule checks")
    check.set_defaults(func=cmd_self_check)

    smoke = sub.add_parser("smoke", help="detector check, then the two smoke quartets")
    smoke.add_argument("--run", required=True)
    smoke.set_defaults(func=_cmd_smoke)

    measure = sub.add_parser("measure", help="one fresh session of the frozen matrix")
    measure.add_argument("--run", required=True)
    measure.add_argument("--session", required=True, choices=("discovery", "replication"))
    measure.add_argument("--order-seed", type=int, required=True)
    measure.set_defaults(func=_cmd_measure)

    analyze = sub.add_parser("analyze", help="rebuild the table, figure, and decision from raw records")
    analyze.add_argument("--run", required=True)
    analyze.set_defaults(func=_cmd_analyze)

    args = parser.parse_args()
    if args.command == "plan" and args.seed != PLAN_SEED:
        parser.error(f"seed must be the frozen plan seed {PLAN_SEED}")
    args.func(args)


def _cmd_smoke(args: argparse.Namespace) -> None:
    from interaction.runner import smoke
    smoke(Path(args.run))


def _cmd_measure(args: argparse.Namespace) -> None:
    from interaction.runner import measure
    measure(Path(args.run), args.session, args.order_seed)


def _cmd_analyze(args: argparse.Namespace) -> None:
    from interaction.runner import analyze
    analyze(Path(args.run))


if __name__ == "__main__":
    main()
