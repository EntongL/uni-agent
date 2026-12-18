"""One independent forward of each GEMM candidate, then time the one that runs.

The second candidate crashed on the first attempt. This process is the
required single retry. A crash is recorded and that candidate is not timed.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

RUN = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec")
DEVICE = "npu:0"
RTOL = 2 ** -13
ATOL = 1e-5


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    torch.npu.set_device(DEVICE)
    reference = load_module(RUN / "p1/artifacts/level3_4_Gemm_Add_ReLU/reference.py", "gemm_ref")
    first = load_module(
        RUN / "p1/episodes_retained/level3_4_Gemm_Add_ReLU-444f9fdb4e9d4b13ada883743a409894/output/kernel_code.py",
        "gemm_a",
    )
    second = load_module(
        RUN / "p1/episodes_retained/level3_4_Gemm_Add_ReLU-80645a3870684111ac9cf2332d3a4dce/output/kernel_code.py",
        "gemm_b",
    )
    base = reference.Model(8192, 8192, (8192,))
    left = first.ModelNew(8192, 8192, (8192,))
    right = second.ModelNew(8192, 8192, (8192,))
    with torch.no_grad():
        left.gemm.weight.copy_(base.gemm.weight)
        left.bias.copy_(base.bias.view_as(left.bias))
        right.weight.copy_(base.gemm.weight)
        right.bias.copy_(base.bias.view_as(right.bias))
    base = base.to(DEVICE).eval()
    left = left.to(DEVICE).eval()
    right = right.to(DEVICE).eval()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20261216)
    hidden = torch.randn(1024, 8192, generator=generator, dtype=torch.float32, device="cpu").to(DEVICE)
    with torch.no_grad():
        ref_out = base(hidden)
        torch.npu.synchronize()
        out_a = left(hidden)
        torch.npu.synchronize()
        err_a = float((out_a - ref_out).abs().max().item())
        out_b = right(hidden)
        torch.npu.synchronize()
        err_b = float((out_b - ref_out).abs().max().item())
    print(json.dumps({"max_error_a": err_a, "max_error_b": err_b, "rtol": RTOL, "atol": ATOL}))


if __name__ == "__main__":
    main()
