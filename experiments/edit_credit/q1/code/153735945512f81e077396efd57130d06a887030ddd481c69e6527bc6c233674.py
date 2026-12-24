import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    X,  # [N, M] input (already transposed), contiguous (canonical contiguous-in-last)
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
    mm = (m < M)
    nn = (n < N)
    mm2 = mm[None, :]
    nn2 = nn[:, None]

    # canonical contiguous-in-last in-tile gather (proven to compile):
    # tile[i, j] = X[m0+i, n0+j] -> shape (BLOCK_M, BLOCK_N)
    src = m[:, None] + (n0 + n[None, :]) * M
    tile = tl.load(X + src, mask=mm2 & nn2).to(tl.float32)

    # |x|^p == x * |x|^(p-1); for p=2 that is |x|^2 = a * a.
    a = tl.abs(tile)
    term = a * a
    for e in range(p - 2):
        term = term * a

    # reduce the in-tile tensor along its j-axis -> per-i vector (shares the
    # proven in-tile shape; this is the divide's operand-2 source).
    col_sum = tl.sum(term, axis=1)

    # reciprocal via where/full/maximum only (no sqrt/pow/exp/log); zero-guarded.
    one = tl.full((BLOCK_M,), 1.0, tl.float32)
    denom = tl.where(col_sum > 0.0, col_sum, one)
    denom = tl.maximum(denom, 1e-12)
    rcp = 1.0 / denom

    tile = tile * rcp[None, :]

    # scatter to Y[m0+i, n0+j] -> dst shape (BLOCK_M, BLOCK_N)
    dst = m[:, None] * N + n[None, :]
    tl.store(Y + dst, tile, mask=mm2 & nn2)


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
