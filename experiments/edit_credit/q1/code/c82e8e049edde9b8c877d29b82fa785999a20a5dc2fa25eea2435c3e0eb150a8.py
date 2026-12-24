import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr,
    M, N,
    REP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    col = pid * BLOCK_N
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask_m = rows < M
    # x: (BLOCK_M, BLOCK_N)
    x = tl.load(x_ptr + rows[:, None] * N + (col + cols)[None, :],
                mask=mask_m[:, None], other=float('inf'))
    # Sort each column (axis 0) ascending.
    # rank[i, c] = number of rows j with (x[j,c] < x[i,c]) or (x[j,c]==x[i,c] and j<=i)
    # x_i: (BLOCK_M, 1, BLOCK_N), x_j: (1, BLOCK_M, BLOCK_N)
    x_i = x[:, None, :]
    x_j = x[None, :, :]
    r_i = rows[:, None, None]
    r_j = rows[None, :, None]
    rank = tl.sum(((x_i < x_j) | ((x_i == x_j) & (r_j <= r_i))).to(tl.int32), axis=1)
    # rank: (BLOCK_M, BLOCK_N)  rank[i, c] = rank of row i in column c
    # repeat_interleave: out_row -> src_row = out_row // REP
    out_rows = tl.arange(0, BLOCK_M * REP)
    mask_out = out_rows < M * REP
    src_row = out_rows // REP
    # match[i, out_row, c] = (rank[i, c] == src_row[out_row])
    match = (rank[:, None, :] == src_row[None, :, None]).to(x.dtype)  # (BLOCK_M, M*REP, BLOCK_N)
    result = tl.sum(x[:, None, :] * match, axis=0)  # (M*REP, BLOCK_N)
    tl.store(out_ptr + out_rows[:, None] * N + (col + cols)[None, :],
             result, mask=mask_out[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        rep = self.repeat_interleave_dimensions
        out = torch.empty((M * rep, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 128
        grid = (N // BLOCK_N,)
        _sort_repeat_interleave_kernel[grid](
            x, out, M, N, REP=rep,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
