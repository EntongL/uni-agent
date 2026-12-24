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
def _argsort_kernel(X, OUT, M, N, ROWS: tl.constexpr):
    # one program per row (last dim of size N, contiguous, padded to ROWS)
    row = tl.program_id(0)
    j = tl.arange(0, ROWS)
    valid = j < N
    xj = tl.load(X + row * N + j, mask=valid, other=float("-inf"))

    # padded ascending rank of every element j (stable):
    # number of j' with (xj' < xj) or (xj' == xj and j' < j), over all ROWS slots.
    le = (xj[:, None] > xj[None, :]) | ((xj[:, None] == xj[None, :]) & (j[:, None] < j[None, :]))
    rank = tl.sum(le.to(tl.int32), 1)

    # stable original index for each ascending rank r (r in 0..N-1):
    # first j such that rank[j] >= r.  Pad slots have rank == ROWS and are never
    # chosen, so this yields exactly the stable ascending-argsort.
    r = tl.arange(0, ROWS)
    le2 = (rank[:, None] >= r[None, :]) & valid[:, None]
    pos = tl.min(tl.where(le2, j[None, :], ROWS - 1), 0)

    tl.store(OUT + row * N + j, pos.to(tl.int64), mask=valid)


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

        ROWS = 256
        while ROWS < N:
            ROWS *= 2
        if ROWS > 1024:
            ROWS = 1024
        out = torch.empty((M, N), device=dev, dtype=torch.int64)
        _argsort_kernel[(M,)](x, out, M, N, ROWS)
        return mask, out
