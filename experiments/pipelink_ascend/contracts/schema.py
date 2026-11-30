"""Stage-contract types for the L1 source combiner.

Diagnostic codes are local to this experiment. They are not PipeLink APIs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


E_DTYPE = "E_DTYPE"
E_LAYOUT = "E_LAYOUT"
E_TILE = "E_TILE"
E_REDUCTION_SCOPE = "E_REDUCTION_SCOPE"
E_SYNC_UNSUPPORTED = "E_SYNC_UNSUPPORTED"
E_ALIAS = "E_ALIAS"
E_TARGET = "E_TARGET"


def stable_hash(payload: str | bytes) -> str:
    if isinstance(payload, str):
        payload = payload.encode()
    return hashlib.sha256(payload).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass
class Diagnostic:
    code: str
    message: str
    stage_id: str | None = None
    edge: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "stage_id": self.stage_id,
            "edge": self.edge,
        }


@dataclass
class ValidationResult:
    ok: bool
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "diagnostics": [item.to_dict() for item in self.diagnostics]}


@dataclass
class GeneratedArtifact:
    group: str
    code_path: str
    code_hash: str
    plan_hash: str
    stage_versions: dict[str, str]
    stage_hashes: dict[str, str]
    compile_options: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "code_path": self.code_path,
            "code_hash": self.code_hash,
            "plan_hash": self.plan_hash,
            "stage_versions": self.stage_versions,
            "stage_hashes": self.stage_hashes,
            "compile_options": self.compile_options,
        }
