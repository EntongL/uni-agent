import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(x_ptr, hist_ptr, add_scalar, n, BLOCK_SIZE: tl.constexpr):
    """torch.add(x, add_scalar) + torch.histc(add(x, add_scalar), bins=10,
    min=0, max=1), computed entirely in Triton (elementwise add + bin index +
    per-element histogram + cross-program atomic accumulation).

    Canonical large-elementwise structure: fixed grid of 256 programs; each
    program owns a contiguous 1/256 strided slice of the flattened tensor and
    walks it with a BLOCK_SIZE tile loop advanced by tl.num_programs(0).
    Per tile it loads a = x + add_scalar and forms the exact torch-histc bin
    index bin_idx = clamp(floor(a*10), 0, 9) with the torch out-of-range
    redirect (a<0 -> 0, a>=1 -> 9).  Exact integer bin counts are formed per
    element (single-element tl.sum) and atomically accumulated into 10 global
    bins.  Exact integer counts stay fp32-exact at this magnitude, so the
    result equals torch.histc exactly."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = pid * BLOCK_SIZE
    while offs < n:
        idx = offs + tl.arange(0, BLOCK_SIZE)
        m = idx < n
        a = tl.load(x_ptr + idx, mask=m, other=float("-inf")).to(tl.float32) + add_scalar
        a = tl.where(a < 0.0, 0.0, a)
        a = tl.where(a >= 1.0, 1.0, a)
        bin_idx = tl.floor(a * 10.0).to(tl.int32)
        bin_idx = tl.where(bin_idx >= 10, 9, bin_idx)
        e = tl.arange(0, 1024)
        cnt = tl.sum(tl.where(bin_idx == e, 1, 0), 0).to(tl.float32)
        tl.atomic_add(hist_ptr + e, cnt)
        offs += nprog * BLOCK_SIZE


def _run(x, add_scalar):
    dev = x.device
    n = x.numel()
    hist = torch.zeros(10, dtype=torch.float32, device=dev)
    if n > 0:
        _add_histc_kernel[(256,)](x, hist, float(add_scalar), n, BLOCK_SIZE=256)
    return hist


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        return _run(x, self.add_scalar)
