import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(
    x_ptr,
    colsum_ptr,
    add_scalar,
    minv,
    maxv,
    nbins,
    total,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    # x and scalar are float32; keep the add in fp32 then round-trip through
    # float64 so that (xs-min)/(max-min)*nbins reproduces torch.histc bit-for-bit.
    offs = tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, NUM_BINS + 1)
    colsum = tl.zeros((NUM_BINS + 1,), dtype=tl.int32)
    # Loop over tiles with tl.program_id(0); each program covers one fixed
    # tile of the flattened tensor (single pass, grid==numel//BLOCK).
    base = tl.program_id(0) * BLOCK_SIZE
    mask = base + offs < total
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    xs = x + add_scalar
    xs64 = xs.to(tl.float64)
    b0f = tl.floor((xs64 - minv) / (maxv - minv) * nbins)
    b1f = tl.floor((xs64 - minv) / (maxv - minv) * nbins + 1.0)
    lo = tl.maximum(b0f, 0.0)
    hi = tl.minimum(b1f, nbins)
    # 2D [BLOCK, BINS+1] per-element indicator: 1.0 where element e contributes
    # to bin j, exactly the contribution the scalar j-loop would add.
    ind = ((lo[:, None] <= col[None, :]) & (col[None, :] < hi[:, None])).to(tl.float32)
    ind = tl.where(mask[:, None], ind, 0.0)
    colsum += tl.sum(ind, axis=0)
    tl.store(colsum_ptr + tl.program_id(0) * (NUM_BINS + 1) + tl.arange(0, NUM_BINS + 1), colsum)


@triton.jit
def _reduce_kernel(
    colsum_ptr,
    hist_ptr,
    P,
    nbins,
    minv,
    maxv,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    # one program: global sum over P program partials -> density.
    acc = tl.zeros((NUM_BINS + 1,), dtype=tl.int64)
    for p in tl.range(0, P):
        c = tl.load(colsum_ptr + p * (NUM_BINS + 1) + tl.arange(0, NUM_BINS + 1))
        acc += c.to(tl.int64)
    nb = tl.arange(0, NUM_BINS)
    msk = nb < nbins
    vals = tl.load(hist_ptr + nb, mask=msk, other=0.0).to(tl.float64)
    # torch.histc normalizes to density = count * nbins / (max-min)
    density = vals * (nbins / (maxv - minv))
    tl.store(hist_ptr + nb, density.to(tl.float32), mask=msk)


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
        NSB = nbins + 1
        BLOCK_SIZE = 128
        P = triton.cdiv(N, BLOCK_SIZE)
        if P > 65535:
            P = 65535
        colsum = torch.zeros((P, NSB), dtype=torch.int32, device=device)
        hist = torch.zeros(nbins, dtype=torch.float32, device=device)
        _histc_kernel[(P,)](
            x, colsum, float(self.add_scalar), minv, maxv, nbins, N,
            BLOCK_SIZE=BLOCK_SIZE, NUM_BINS=nbins,
        )
        _reduce_kernel[(1,)](
            colsum, hist, P, nbins, minv, maxv,
            BLOCK_SIZE=32, NUM_BINS=nbins,
        )
        return hist


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
