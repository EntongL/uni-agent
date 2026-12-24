import torch
import triton
import triton.language as tl


# Operator: y[m, c] = sum_{r <= m} log(x[r, c])   (inclusive cumsum of log along dim 0)
#
# One program per (row-tile, col-tile).  For each output row-tile it streams the
# causal prefix of the column -- every earlier row-tile plus the current tile --
# with tl.load / tl.log / tl.sum, and stores the running per-column sum.  This
# keeps the full prefix computation in Triton (no host-side torch.cumsum) while
# looping over the tile dimension rather than holding one row's whole column.
@triton.jit
def _log_cumsum_kernel(X, Y, M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    ti = tl.program_id(0)          # which output row-tile to write
    cj = tl.program_id(1)          # which column-tile
    col = cj * BLOCK_N + tl.arange(0, BLOCK_N)
    cmask = col < N
    base = X + col

    # 1) accumulate the running sum of all tiles strictly before this one.
    run = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for t in tl.range(0, ti):
        r = t * BLOCK_M + tl.arange(0, BLOCK_M)
        vm = tl.load(base + r[:, None] * N, mask=(r[:, None] < M) & cmask[None, :],
                     other=1.0)
        run += tl.sum(tl.log(vm), axis=0)

    # 2) inclusive prefix inside this tile plus the running prefix.
    r = ti * BLOCK_M + tl.arange(0, BLOCK_M)
    vm = tl.load(base + r[:, None] * N, mask=(r[:, None] < M) & cmask[None, :], other=1.0)
    v = tl.log(vm)
    res = run[None, :] + tl.cumsum(v, axis=0)
    tl.store(Y + r[:, None] * N + col[None, :], res,
             mask=(r[:, None] < M) & cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_M = 64
        BLOCK_N = max(16, triton.next_power_of_2(N))
        num_tiles = triton.cdiv(M, BLOCK_M)
        grid = (num_tiles, triton.cdiv(N, BLOCK_N))
        _log_cumsum_kernel[grid](x, y, M, N,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
