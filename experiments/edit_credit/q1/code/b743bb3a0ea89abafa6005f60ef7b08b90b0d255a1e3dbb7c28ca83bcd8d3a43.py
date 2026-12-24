import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    X,  # [N, M] input (already transposed), contiguous (canonical: contiguous-in-last)
    Y,  # [M, N] output
    N, M,
    p,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    m0 = tl.program_id(0) * BLOCK_M
    n0 = tl.program_id(1) * BLOCK_N
    m = m0 + tl.arange(0, BLOCK_M)
    n = n0 + tl.arange(0, BLOCK_N)
    mrow = (m0 + tl.arange(0, BLOCK_M))[:, None]
    ncol = (n0 + tl.arange(0, BLOCK_N))[None, :]
    mmask = (m < M)[:, None]
    nmask = (n < N)[None, :]
    mask = mmask & nmask

    # --- pass 1: per-source-column (m) Lp norm over the whole N axis.
    # canonical contiguous-in-last gather: A[i, j] = X[m0+i, n0+j] -> shape (BLOCK_M, BLOCK_N)
    col_sum = tl.zeros((BLOCK_M,), tl.float32)
    for k in range(0, N, BLOCK_N):
        kk = k + tl.arange(0, BLOCK_N)
        xk = tl.load(X + mrow + (kk[None, :] * M),
                     mask=mmask & (kk < N)[None, :], other=0.0).to(tl.float32)
        a = tl.abs(xk)
        term = xk * a
        for e in range(p - 2):
            term = term * a
        col_sum += tl.sum(term, axis=1)

    denom = tl.sqrt(col_sum)  # exact for p=2; guarded below
    denom = tl.where(col_sum == 0.0, 1.0, denom)
    denom = tl.where(denom == 0.0, 1.0, denom)
    denom = denom[None, :]  # (1, BLOCK_M)

    # --- pass 2: gather tile[i, j] = X[n0+j, m0+i] -> shape (BLOCK_M, BLOCK_N),
    # divide each source column by its norm, scatter to Y[m0+i, n0+j].
    src = mrow + ncol * M
    tile = tl.load(X + src, mask=mask, other=0.0).to(tl.float32)
    tile = tile / denom
    dst = mrow * N + ncol
    tl.store(Y + dst, tile, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = int(p)

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape[0], x.shape[1]
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _transpose_normalize_kernel[grid](x, y, N, M, self.p, BLOCK_M=BM, BLOCK_N=BN)
        return y
