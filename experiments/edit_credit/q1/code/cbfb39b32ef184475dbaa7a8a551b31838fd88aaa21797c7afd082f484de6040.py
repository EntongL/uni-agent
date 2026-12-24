import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stage1_kernel(X1, X2, LOGS, SGN,
                   M, N, SPLIT, S,
                   BN: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // SPLIT
    chunk = pid % SPLIT
    base_off = chunk * BN
    offs = tl.arange(0, BN)
    mask = base_off + offs < N
    addr = row * N + base_off + offs
    d = tl.load(X1 + addr, mask=mask, other=0.0) - tl.load(X2 + addr, mask=mask, other=0.0)
    mag = tl.abs(d)
    safe = tl.where(mag < 1e-38, 1.0, mag)
    s = tl.sum(tl.where(mask, tl.log2(safe), 0.0), axis=0)
    g = tl.sum(tl.where(mask, (mag - 1.0) / (mag + 1.0), 0.0), axis=0)
    tl.store(LOGS + row * S + chunk, s)
    tl.store(SGN + row * S + chunk, g)


@triton.jit
def _stage2_kernel(LOGS, SGN, OUT,
                   M, SPLIT, S,
                   BP: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BP)
    mask = offs < SPLIT
    base = row * S + offs
    s = tl.sum(tl.load(LOGS + base, mask=mask, other=0.0), axis=0)
    g = tl.sum(tl.load(SGN + base, mask=mask, other=0.0), axis=0)
    prod = tl.exp2(s) * tl.exp(g)
    tl.store(OUT + row, prod)


def _next_pow2(n):
    b = 1
    while b < n:
        b *= 2
    return b


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        BN = 32
        SPLIT = triton.cdiv(N, BN)
        S = SPLIT + 1
        dev, dt = x1.device, x1.dtype
        LOGS = torch.empty((M, S), device=dev, dtype=dt)
        SGN = torch.empty((M, S), device=dev, dtype=dt)
        _stage1_kernel[(M * SPLIT,)](x1, x2, LOGS, SGN, M, N, SPLIT, S, BN=BN)
        out = torch.empty((M,), device=dev, dtype=dt)
        _stage2_kernel[(M,)](LOGS, SGN, out, M, SPLIT, S, BP=_next_pow2(SPLIT))
        return out
