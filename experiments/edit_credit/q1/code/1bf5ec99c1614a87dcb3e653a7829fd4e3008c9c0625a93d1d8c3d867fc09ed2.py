import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(
    x_ptr,
    hist_ptr,
    add_scalar,
    minv,
    maxv,
    nbins,
    total,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    xs = x + add_scalar
    b0 = (xs - minv) / (maxv - minv) * nbins
    b1 = (xs - minv) / (maxv - minv) * nbins + 1.0
    b0f = tl.floor(b0)
    b1f = tl.floor(b1)
    lo = tl.maximum(b0f, 0.0)
    hi = tl.minimum(b1f, nbins)
    cnt = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    for j in tl.static_range(0, NUM_BINS + 1):
        jf = tl.cast(j, tl.float64)
        m = (lo <= jf) & (jf < hi)
        cnt = tl.where(m, cnt + 1, cnt)
    tl.store(hist_ptr + pid * (NUM_BINS + 1) + tl.arange(0, NUM_BINS + 1), cnt)


@triton.jit
def _reduce_kernel(
    part_ptr,
    hist_ptr,
    P,
    nbins,
    minv,
    maxv,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    for p in tl.range(0, P):
        c = tl.load(part_ptr + p * (NUM_BINS + 1) + tl.arange(0, NUM_BINS + 1))
        acc += c
    vals = tl.load(hist_ptr + offs, mask=offs < nbins, other=0.0).to(tl.float64)
    # normalize to density: density = count * nbins / (max-min)
    density = vals.to(tl.float64) * (nbins / (maxv - minv))
    tl.store(hist_ptr + offs, density.to(tl.float32), mask=offs < nbins)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        device = x.device
        x = x.contiguous()
        N = x.numel()
        nbins = 10
        minv = 0.0
        maxv = 1.0
        NSB = nbins + 1  # 11 partial columns
        BLOCK_SIZE = 256
        P = triton.cdiv(N, BLOCK_SIZE)
        if P > 65535:
            P = 65535
        partial = torch.zeros((P, NSB), dtype=torch.int64, device=device)
        hist = torch.zeros(nbins, dtype=torch.float32, device=device)
        _histc_kernel[(P,)](
            x, partial, float(self.add_scalar), minv, maxv, nbins, N,
            BLOCK_SIZE=BLOCK_SIZE, NUM_BINS=nbins,
        )
        _reduce_kernel[(1,)](
            partial, hist, P, nbins, minv, maxv,
            BLOCK_SIZE=32, NUM_BINS=nbins,
        )
        return hist


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
