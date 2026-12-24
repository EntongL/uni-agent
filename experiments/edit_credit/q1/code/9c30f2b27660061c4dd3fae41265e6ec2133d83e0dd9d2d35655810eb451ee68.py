import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, TH, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    base = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + base, mask=mask, other=float("-inf"))
    th = tl.load(TH)
    msk = (x >= th) & mask
    tl.store(OUT + base, msk, mask=mask)


@triton.jit
def _argsort_kernel(X, RK, OUT, N, ROWS: tl.constexpr, NTILES: tl.constexpr, TILE: tl.constexpr):
    # one program per row; chunked stable ascending argsort of the row of length N
    row = tl.program_id(0)
    xbase = X + row * N
    rbase = RK + row * ROWS
    obase = OUT + row * N
    jj = tl.arange(0, ROWS)
    rank = tl.zeros((ROWS,), tl.int32)
    for t in tl.range(0, NTILES):
        cbase = t * TILE
        cv = tl.load(xbase + cbase + jj, mask=(cbase + jj) < N, other=float("-inf"))
        lt = (rank[:, None] > cv[None, :]) | ((rank[:, None] == cv[None, :]) & (jj[:, None] < (cbase + jj)[None, :]))
        rank += tl.sum(lt.to(tl.int32), 1)
    tl.store(rbase + jj, rank, mask=jj < N)
    r = tl.zeros((ROWS,), tl.int32)
    for t in tl.range(0, NTILES):
        cbase = t * TILE
        rk = tl.load(rbase + cbase + jj, mask=(cbase + jj) < N, other=0)
        le = rk[:, None] >= r[None, :]
        pos = tl.min(tl.where(le, cbase + jj[:, None], 2147483647), 0)
        r += tl.sum(le.to(tl.int32), 0)
        tl.store(obase + cbase + jj, pos.to(tl.int64), mask=(cbase + jj) < N)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        M, N = x.shape
        dev = x.device
        th = torch.tensor([self.threshold], device=dev, dtype=x.dtype)
        mask = torch.empty((M, N), device=dev, dtype=torch.bool)
        BM = 32
        BN = 64
        _ge_mask_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x, th, mask, M, N, BM, BN)

        ROWS = 64
        while ROWS < N:
            ROWS *= 2
        ROWS = max(ROWS, 64)
        rk = torch.empty((M, ROWS), device=dev, dtype=torch.int32)
        out = torch.empty((M, N), device=dev, dtype=torch.int64)
        _argsort_kernel[(M,)](x, rk, out, N, ROWS, (N + ROWS - 1) // ROWS, ROWS)
        return mask, out
