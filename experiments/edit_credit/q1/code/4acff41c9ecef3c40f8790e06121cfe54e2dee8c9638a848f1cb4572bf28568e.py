import torch
import triton
import triton.language as tl


# Cumulative minimum along dim 0 of a 2D tensor X of shape (M, N).
# out[i, j] = min(X[0, j], X[1, j], ..., X[i, j])
#
# Layout strategy: launch one program per column-block. Each program handles
# BLOCK_N columns and loops over all M rows sequentially, keeping a running
# per-column minimum register and writing each row's result. M is small (64),
# so a scalar-row sequential loop over M with a vector of BLOCK_N lanes is fine.


@triton.jit
def _cummin_dim0_scalarrows(X, OUT, M, N, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    col0 = pid_n * BLOCK_N
    col_off = col0 + tl.arange(0, BLOCK_N)
    col_mask = col_off < N

    running = tl.full((BLOCK_N,), float('inf'), dtype=X.dtype.element_ty)
    for i in tl.range(0, M):
        ptr = X + i * N + col_off
        val = tl.load(ptr, mask=col_mask, other=float('inf'))
        running = tl.minimum(running, val)
        optr = OUT + i * N + col_off
        tl.store(optr, running, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = 32
        # number of column blocks
        num_n_blocks = triton.cdiv(N, BLOCK_N)
        _cummin_dim0_scalarrows[(num_n_blocks,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
