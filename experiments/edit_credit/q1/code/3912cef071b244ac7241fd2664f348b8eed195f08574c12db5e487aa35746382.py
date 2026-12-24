import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(X, Result, N, BLOCK: tl.constexpr, HBLOCK: tl.constexpr, HBINS: tl.constexpr):
    # Single program, single launch.
    # 1) tanh + coarse histogram over [-1, 1]
    bins = tl.zeros((HBINS,), dtype=tl.int32)
    for start in range(0, N, HBLOCK):
        offs = start + tl.arange(0, HBLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.math.tanh(x)
        idx = ((y + 1.0) * (HBINS / 2.0)).to(tl.int32)
        idx = tl.minimum(idx, HBINS - 1)
        onehot = tl.where(tl.arange(0, HBINS)[None, :] == idx[:, None], 1, 0)
        bins += tl.sum(onehot.to(tl.int32), 0)
    half = N // 2
    cdf = tl.cumsum(bins, 0)
    arange = tl.arange(0, HBINS)
    lo_bin = tl.maximum(tl.sum(tl.where(cdf > (half - 1), 1, 0), 0) - 1, 0)
    hi_bin = tl.maximum(tl.sum(tl.where(cdf >= (half + 1), 1, 0), 0) - 1, 0)
    bin_w = 2.0 / HBINS
    lo_before = tl.sum(tl.where(arange < lo_bin, bins, 0), 0)
    lo_rank = (half - 1) - lo_before
    hi_before = tl.sum(tl.where(arange < hi_bin, bins, 0), 0)
    hi_rank = half - hi_before

    # 2) refine lower median within its bin by value binary search
    lo_edge = -1.0 + lo_bin * bin_w
    hi_edge = lo_edge + bin_w
    vlo = lo_edge
    vhi = hi_edge
    for _ in range(30):
        vmid = (vlo + vhi) / 2
        c = tl.zeros((), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=0.0)
            y = tl.math.tanh(x)
            inb = (y >= lo_edge) & (y < hi_edge)
            c += tl.sum(tl.where(inb & (y < vmid), 1, 0).to(tl.int32), 0)
        if c < lo_rank:
            vlo = vmid
        else:
            vhi = vmid
    lo_val = (vlo + vhi) / 2

    # 3) refine upper median within its bin by value binary search
    u_lo_edge = -1.0 + hi_bin * bin_w
    u_hi_edge = u_lo_edge + bin_w
    ulo = u_lo_edge
    uhi = u_hi_edge
    for _ in range(30):
        umid = (ulo + uhi) / 2
        c = tl.zeros((), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=0.0)
            y = tl.math.tanh(x)
            inb = (y >= u_lo_edge) & (y < u_hi_edge)
            c += tl.sum(tl.where(inb & (y < umid), 1, 0).to(tl.int32), 0)
        if c < hi_rank:
            ulo = umid
        else:
            uhi = umid
    hi_val = (ulo + uhi) / 2

    result = (lo_val + hi_val) / 2
    tl.store(Result, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        result = torch.empty(1, device=x.device, dtype=x.dtype)
        _tanh_median_kernel[(1,)](x, result, n, BLOCK=1024, HBLOCK=256, HBINS=4096)
        return result.reshape(())
