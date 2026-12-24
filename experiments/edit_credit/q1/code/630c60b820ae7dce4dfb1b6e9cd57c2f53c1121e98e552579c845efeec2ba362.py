import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _hist_and_median(Y, OUT, N, BLOCK: tl.constexpr, NBINS: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr):
    bin_width = (HI - LO) / NBINS
    hist = tl.zeros((NBINS,), dtype=tl.int32)
    SUB: tl.constexpr = 128
    for start in range(0, N, BLOCK):
        for s in range(0, BLOCK, SUB):
            sub_offs = start + s + tl.arange(0, SUB)
            sub_mask = sub_offs < N
            sub_v = tl.load(Y + sub_offs, mask=sub_mask, other=0.0)
            sub_idx = tl.minimum(tl.maximum(((sub_v - LO) / bin_width).to(tl.int32), 0), NBINS - 1)
            onehot = tl.where(tl.arange(0, NBINS)[None, :] == sub_idx[:, None], 1, 0)
            hist += tl.sum(onehot, axis=0).to(tl.int32)
    n = N
    k_low = (n - 1) // 2
    k_high = n // 2
    cum = tl.cumsum(hist, axis=0)
    bin_low = tl.sum(tl.where(cum >= (k_low + 1), 1, 0), axis=0) - 1
    bin_high = tl.sum(tl.where(cum >= (k_high + 1), 1, 0), axis=0) - 1
    val_low = LO + (bin_low.to(tl.float32) + 0.5) * bin_width
    val_high = LO + (bin_high.to(tl.float32) + 0.5) * bin_width
    result = (val_low + val_high) * 0.5
    tl.store(OUT, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)
        BLOCK = 4096
        grid = ((n + BLOCK - 1) // BLOCK,)
        _tanh_kernel[grid](x, y, n, BLOCK=BLOCK, num_warps=8)

        out = torch.empty((), device=x.device, dtype=x.dtype)
        _hist_and_median[(1,)](y, out, n, BLOCK=1024, NBINS=4096, LO=-1.0, HI=1.0, num_warps=8)
        return out
