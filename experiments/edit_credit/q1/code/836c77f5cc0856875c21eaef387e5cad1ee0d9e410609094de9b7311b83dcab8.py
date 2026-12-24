import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stage1_kernel(X1, X2, LOGS, CNT,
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
    s = tl.sum(tl.where(mask, tl.exp2(tl.log2(safe)), 0.0), axis=0)
    cnt = tl.sum(tl.where(mask, tl.where(d < 0, 1, 0), 0), axis=0)
    tl.store(LOGS + row * S + chunk, s)
    tl.store(CNT + row * S + chunk, cnt)


@triton.jit
def _stage2_kernel(LOGS, CNT, OUT,
                   M, SPLIT, S,
                   BP: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BP)
    mask = offs < SPLIT
    base = row * S + offs
    s = tl.sum(tl.load(LOGS + base, mask=mask, other=0.0), axis=0)
    c = tl.sum(tl.load(CNT + base, mask=mask, other=0), axis=0)
    even = (2 * c) % 2
    prod = tl.exp2(s)
    out = tl.where(even == 0, prod, -prod)
    tl.store(OUT + row, out)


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
        CNT = torch.empty((M, S), device=dev, dtype=torch.int32)
        _stage1_kernel[(M * SPLIT,)](x1, x2, LOGS, CNT, M, N, SPLIT, S, BN=BN)
        out = torch.empty((M,), device=dev, dtype=dt)
        _stage2_kernel[(M,)](LOGS, CNT, out, M, SPLIT, S, BP=_next_pow2(SPLIT))
        return out
