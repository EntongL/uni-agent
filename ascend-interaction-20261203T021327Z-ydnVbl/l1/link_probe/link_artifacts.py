"""Splice a caller TTIR artifact with a component TTIR artifact.

This program reads the two artifacts and their manifests. It must not open
component Python source. A failed contract check writes diagnostics and does
not emit a module.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from irutil import build_module, extract_functions, rename_definition, signature_diagnostic, stable_hash


def diagnose(caller: dict, component: dict) -> list[dict]:
    diagnostics = []
    if component.get("synchronization") not in (None, "none"):
        diagnostics.append(
            {
                "code": "E_SYNC_UNSUPPORTED",
                "message": f"{component['component_id']} requests {component.get('synchronization')}",
                "stage_id": component["component_id"],
            }
        )
    required = caller.get("requires_completion")
    if required and component.get("consumes_completion") != required:
        diagnostics.append(
            {
                "code": "E_REDUCTION_SCOPE",
                "message": f"{component['component_id']} does not consume completion '{required}'",
                "stage_id": component["component_id"],
                "edge": required,
            }
        )
    expected_domain = caller.get("component_domain")
    actual_domain = component.get("execution_domain")
    if expected_domain and actual_domain != expected_domain:
        diagnostics.append(
            {
                "code": "E_TARGET",
                "message": f"{component['component_id']} domain {actual_domain} does not match {expected_domain}",
                "stage_id": component["component_id"],
            }
        )
    expected = caller["expected_signature"]
    actual = component["signature"]
    if expected != actual:
        diagnostics.append(
            {
                "code": signature_diagnostic(expected, actual),
                "message": f"signature {actual} does not match caller interface {expected}",
                "stage_id": component["component_id"],
                "edge": caller["call_symbol"],
            }
        )
    return diagnostics


def link(caller_manifest: Path, component_manifest: Path, output: Path) -> dict:
    caller = json.loads(caller_manifest.read_text())
    component = json.loads(component_manifest.read_text())
    caller_text = Path(caller["artifact"]).read_text()
    component_text = Path(component["artifact"]).read_text()
    diagnostics = diagnose(caller, component)
    if diagnostics:
        return {
            "ok": False,
            "diagnostics": diagnostics,
            "caller_hash": caller["artifact_hash"],
            "component_hash": component["artifact_hash"],
            "output": None,
        }
    pieces = []
    defined = []
    for function in extract_functions(component_text):
        text = function["text"]
        name = function["name"]
        if name == component["symbol"]:
            text = rename_definition(text, caller["call_symbol"])
            name = caller["call_symbol"]
        if name in defined:
            continue
        pieces.append((name, text))
        defined.append(name)
    caller_functions = extract_functions(caller_text)
    parts = [function["text"] for function in caller_functions]
    have = {function["name"] for function in caller_functions}
    for name, text in pieces:
        if name in have:
            continue
        parts.append(text)
    module = build_module([part.rstrip() for part in parts])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(module)
    return {
        "ok": True,
        "diagnostics": [],
        "caller_hash": stable_hash(caller_text),
        "caller_manifest_hash": caller["artifact_hash"],
        "component_id": component["component_id"],
        "component_hash": stable_hash(component_text),
        "output": str(output),
        "output_hash": stable_hash(module),
        "call_count": module.count("tt.call"),
        "contains_component_symbol": f"@{caller['call_symbol']}" in module,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caller", type=Path, required=True)
    parser.add_argument("--component", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--forbid", action="append", default=[])
    args = parser.parse_args()
    forbidden = {str(Path(path).resolve()) for path in args.forbid}
    opened: list[str] = []

    def audit(event, event_args):
        if event != "open" or not event_args:
            return
        name = event_args[0]
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        if isinstance(name, str):
            opened.append(name)

    sys.addaudithook(audit)
    result = link(args.caller, args.component, args.out)
    leaked = []
    for name in opened:
        try:
            resolved = str(Path(name).resolve())
        except OSError:
            continue
        if resolved in forbidden:
            leaked.append(resolved)
    result["opened_component_source"] = leaked
    result["source_reread"] = bool(leaked)
    if leaked:
        result["ok"] = False
        result["diagnostics"].append(
            {
                "code": "E_SOURCE_REREAD",
                "message": f"linker opened component source {leaked}",
            }
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
