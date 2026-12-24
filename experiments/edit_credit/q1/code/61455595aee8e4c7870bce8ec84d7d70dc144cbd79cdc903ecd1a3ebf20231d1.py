import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    ax = tl.abs(x)
    sgn = tl.where(x >= 0, 1.0, -1.0)
    return sgn * (1.0 - 2.0 * tl.exp(-2.0 * ax))


@triton.jit
def _k1_chunkmax(X, CMAX, N, BC: tl.constexpr, BP: tl.constexpr):
    row = tl.program_id(0)
    pc = tl.program_id(1)
    c0 = pc * BP
    offs = tl.arange(0, BC)
    mrow = tl.full((BP,), float("-inf"), tl.float32)
    for b in range(BP):
        base = row * N + c0 + b * BC
        mask = offs < N - c0 - b * BC
        x = tl.load(X + base + offs, mask=mask)
        mrow = tl.maximum(mrow, tl.max(_tanh(x), 0))
    offs2 = tl.arange(0, BP)
    tl.store(CMAX + row * (N // BC) + c0 + offs2, mrow)


@triton.jit
def _k2_rowmax(CMAX, MROW, N, BC: tl.constexpr, BP: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BP)
    mrow = tl.full((BP,), float("-inf"), tl.float32)
    for b in range(BP):
        v = tl.load(CMAX + row * (N // BC) + b * BP + offs)
        mrow = tl.maximum(mrow, v)
    tl.store(MROW + row, tl.max(mrow, 0))


@triton.jit
def _k3_chunksum(X, MROW, CSUM, N, BC: tl.constexpr, BP: tl.constexpr):
    row = tl.program_id(0)
    pc = tl.program_id(1)
    c0 = pc * BP
    m = tl.load(MROW + row)
    offs = tl.arange(0, BC)
    srow = tl.zeros((BP,), tl.float32)
    for b in range(BP):
        base = row * N + c0 + b * BC
        mask = offs < N - c0 - b * BC
        x = tl.load(X + base + offs, mask=mask)
        srow += tl.sum(tl.exp(_tanh(x) - m), 0)
    offs2 = tl.arange(0, BP)
    tl.store(CSUM + row * (N // BC) + c0 + offs2, srow)


@triton.jit
def _k4_rowsum(CSUM, SROW, N, BC: tl.constexpr, BP: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BP)
    srow = tl.zeros((BP,), tl.float32)
    for b in range(BP):
        srow += tl.load(CSUM + row * (N // BC) + b * BP + offs)
    tl.store(SROW + row, tl.sum(srow, 0))


@triton.jit
def _k5_norm(X, MROW, SROW, OUT, N, BC: tl.constexpr, BP: tl.constexpr):
    row = tl.program_id(0)
    pc = tl.program_id(1)
    c0 = pc * BP
    m = tl.load(MROW + row)
    s = tl.load(SROW + row)
    offs = tl.arange(0, BC)
    for b in range(BP):
        base = row * N + c0 + b * BC
        mask = offs < N - c0 - b * BC
        x = tl.load(X + base + offs, mask=mask)
        out = tl.exp(_tanh(x) - m) / s
        tl.store(OUT + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        rows = x.shape[0]
        N = x.numel() // rows
        dev = x.device
        dtype = x.dtype
        out = torch.empty_like(x)
        BC = 1024
        NP = N // BC
        BP = 16
        NCH = NP // BP
        assert N % BC == 0 and NP % BP == 0, (N, NP)
        cmax = torch.empty((rows, NP), dtype=dtype, device=dev)
        csum = torch.empty((rows, NP), dtype=dtype, device=dev)
        mrow = torch.empty((rows,), dtype=dtype, device=dev)
        srow = torch.empty((rows,), dtype=dtype, device=dev)
        g1 = (rows, NCH)
        g2 = (rows,)
        _k1_chunkmax[g1](x, cmax, N, BC=BC, BP=BP)
        _k2_rowmax[g2](cmax, mrow, N, BC=BC, BP=BP)
        _k3_chunksum[g1](x, mrow, csum, N, BC=BC, BP=BP)
        _k4_rowsum[g2](csum, srow, N, BC=BC, BP=BP)
        _k5_norm[g1](x, mrow, srow, out, N, BC=BC, BP=BP)
        return out.view(shape)
