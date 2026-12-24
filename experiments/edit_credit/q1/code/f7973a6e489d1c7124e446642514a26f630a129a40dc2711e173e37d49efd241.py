import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    X,  # [N, M] input (already transposed), contiguous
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
    # gather transposed tile: tile[i, j] = X[n0+j, m0+i] -> shape (BLOCK_M, BLOCK_N)
    src = (m0 + tl.arange(0, BLOCK_M))[:, None] + (n0 + tl.arange(0, BLOCK_N))[None, :] * M
    tile = tl.load(X + src, mask=((m < M)[:, None]) & ((n < N)[None, :]), other=0.0)
    tile = tile.to(tl.float32)
    # per-source-column (m) Lp norm over the whole N axis (loop tiles of BLOCK_N)
    # |x|^p == x * |x|^(p-1) with an integer exponent, avoiding tl.pow / tl.exp.
    col_sum = tl.zeros((BLOCK_M,), tl.float32)
    for k in range(0, N, BLOCK_N):
        kk = k + tl.arange(0, BLOCK_N)
        xk = tl.load(X + (m0 + tl.arange(0, BLOCK_M))[None, :]
                     + kk[:, None] * M,
                     mask=(kk < N)[:, None] & (m < M)[None, :], other=0.0).to(tl.float32)
        a = tl.abs(xk)
        term = xk * a
        for e in tl.static_range(p - 2):
            term = term * a
        col_sum += tl.sum(term, axis=0)
    # denom = col_sum ** (1/p) == exp(ln(col_sum)/p); guard col_sum==0
    denom = tl.exp(tl.log(tl.maximum(col_sum, 1e-12)) / p)
    denom = tl.where(col_sum == 0.0, 1.0, denom)
    denom = tl.where(denom == 0.0, 1.0, denom)
    tile = tile / denom[None, :]
    # scatter to Y[m0+i, n0+j] -> dst shape (BLOCK_M, BLOCK_N)
    dst = (m0 + tl.arange(0, BLOCK_M))[:, None] * N + (n0 + tl.arange(0, BLOCK_N))[None, :]
    tl.store(Y + dst, tile, mask=((m < M)[:, None]) & ((n < N)[None, :]))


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
