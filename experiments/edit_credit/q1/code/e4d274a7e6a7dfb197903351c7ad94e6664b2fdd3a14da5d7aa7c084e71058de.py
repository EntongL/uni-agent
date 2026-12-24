import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hist_kernel(X, Hist, N, BLOCK: tl.constexpr, NBINS: tl.constexpr):
    """Compute tanh(x) and build histogram in one pass."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for i in range(pid * BLOCK, N, nprog * BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        t = tl.math.tanh(x)
        bin_idx = ((t + 1.0) * (NBINS / 2.0)).to(tl.int32)
        bin_idx = tl.minimum(tl.maximum(bin_idx, 0), NBINS - 1)
        tl.atomic_add(Hist + bin_idx, 1, mask=mask)


@triton.jit
def _find_median_kernel(Hist, Out, N, NBINS: tl.constexpr):
    """Find median from histogram using cumulative sum."""
    target = N // 2
    cumsum = tl.zeros([1], dtype=tl.int32)
    median_bin = tl.zeros([1], dtype=tl.int32)
    for b in range(NBINS):
        cnt = tl.load(Hist + b)
        if (cumsum < target) & (cumsum + cnt > target):
            median_bin = b
        cumsum += cnt

    bin_lo = median_bin / NBINS * 2.0 - 1.0
    bin_hi = (median_bin + 1) / NBINS * 2.0 - 1.0
    result = (bin_lo + bin_hi) / 2.0
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        device = x.device
        NBINS = 65536
        hist = torch.zeros(NBINS, dtype=torch.int32, device=device)
        out = torch.zeros(1, dtype=x.dtype, device=device)

        BLOCK = 4096
        GRID = 256

        _tanh_hist_kernel[(GRID,)](x, hist, N, BLOCK=BLOCK, NBINS=NBINS)
        _find_median_kernel[(1,)](hist, out, N, NBINS=NBINS)

        return out[0]
