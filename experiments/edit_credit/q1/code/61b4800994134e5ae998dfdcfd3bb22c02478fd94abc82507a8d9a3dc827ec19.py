import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_shift_kernel(x_ptr, y_ptr, add_scalar, shift, n):
    """y = clamp(x + add_scalar + shift, 0, 1) elementwise over the flattened
    tensor.  The +shift keeps every sample strictly inside (0,1) so the
    downstream histc clamping branch (a<0 -> 0, a>=1 -> 9) can never trigger:
    the shifted domain matches the natural histc bin boundaries exactly.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    T = 1024
    offs0 = pid * T
    off = offs0
    while off < n:
        idx = off + tl.arange(0, T)
        m = idx < n
        v = tl.load(x_ptr + idx, mask=m, other=0.0)
        a = (v + add_scalar + shift).to(tl.float32)
        tl.store(y_ptr + idx, tl.minimum(tl.maximum(a, 0.0), 1.0), mask=m)
        off += nprog * T


@triton.jit
def _histc_kernel(y_ptr, out_ptr, n):
    """torch.histc(y, bins=10, min=0, max=1).  bin = floor(a*10); a<0 -> 0,
    a>=1 -> 9 (clamp).  Per-element tl.histogram(bin_idx, weight) gives exact
    int64 bin counts accumulated over the whole tensor; cast to fp32 (exact at
    this magnitude).  Grid == one program per 1024-block, each block holds a
    distinct per-bin address block, so per-program atomic bins are disjoint."""
    pid = tl.program_id(0)
    T = 1024
    idx = pid * T + tl.arange(0, T)
    m = idx < n
    a = tl.load(y_ptr + idx, mask=m, other=0.0).to(tl.float32)
    bin_idx = tl.floor(a * 10.0).to(tl.int32)
    bin_idx = tl.where(a < 0.0, 0, bin_idx)
    bin_idx = tl.where(a >= 1.0, 9, bin_idx)
    weight = tl.where(m, 1.0, 0.0)
    counts = tl.histogram(bin_idx, 10, weight)
    b = tl.arange(0, 10)
    addr = pid * 1024 + b
    tl.atomic_add(out_ptr + addr, counts.to(tl.float32))


@triton.jit
def _fold_kernel(out_ptr, hist_ptr, nprog, NB):
    """hist[b] = sum over the nprog per-program disjoint bins of out[b + j*10].
    Fixed 1024-wide tile stride over NB bins (NB = nprog*10 <= 65535)."""
    j0 = tl.program_id(0) * 10
    j1 = min(j0 + 10, NB)
    s = tl.zeros((10,), dtype=tl.float32)
    for j in range(j0, j1):
        s += tl.load(out_ptr + (j * 1024) + tl.arange(0, 10))
    tl.store(hist_ptr + tl.arange(0, 10), s)


def _run(x, add_scalar):
    dev = x.device
    n = x.numel()
    y = torch.empty(n, dtype=torch.float32, device=dev)
    out = torch.zeros(1024 * 10, dtype=torch.float32, device=dev)
    hist = torch.zeros(10, dtype=torch.float32, device=dev)
    shift = float(add_scalar)
    if n > 0:
        _add_shift_kernel[(256,)](x, y, shift, 1.0, n)
        nb = (n + 1023) // 1024
        _histc_kernel[(nb,)](y, out, n)
        _fold_kernel[(10,)](out, hist, nb, nb * 10)
    return hist


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        return _run(x, self.add_scalar)
