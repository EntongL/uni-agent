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
    # Load full column of M elements as a 2-D (BLOCK_M, BLOCK_N) block.
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask_m = rows < M
    x = tl.load(x_ptr + rows[:, None] * N + (col + cols)[None, :],
                mask=mask_m[:, None], other=float('inf'))
    # Sort each column ascending using a 2-D rank matrix.
    # rank[i, j] = number of elements in column j that are <= x[i, j]
    # (ties broken by index so the result is a stable-ish permutation).
    less = (x[:, :, None] <= x[:, None, :]) & ((rows < M)[:, None, None] & (rows < M)[None, :, None])
    # For stable tie-break, when equal prefer smaller index:
    # count elements j' with (x[j'] < x[j]) or (x[j'] == x[j] and j' <= j)
    x_i = x[:, :, None]
    x_j = x[:, None, :]
    r_i = rows[:, None, None]
    r_j = rows[None, :, None]
    rank = tl.sum(((x_i < x_j) | ((x_i == x_j) & (r_j <= r_i))).to(tl.int32), axis=2)
    # rank is (BLOCK_M, BLOCK_M, BLOCK_N): rank[i, j, c] = rank of element i in column c
    # Build output: out_row (0..M*REP-1), source row = out_row // REP
    out_rows = tl.arange(0, BLOCK_M * REP)
    mask_out = out_rows < M * REP
    src_row = out_rows // REP
    # For each out_row, we need the element whose rank == src_row in each column.
    # out_value[out_row, c] = x[i, c] where rank[i, src_row_match] ...
    # We want, for column c, the element i such that rank[i, ?, c] == src_row.
    # rank[i, j, c] gives rank of element i. So we need i where rank[i, i, c] == src_row.
    # diag: rank[i, i, c].
    # Build match matrix: match[i, out_row, c] = (rank[i, i, c] == out_row // REP)
    # Then out[out_row, c] = sum over i of x[i, c] * match[i, out_row, c]
    diag_rank = tl.sum((rank * (r_i == r_j)).to(tl.int32), axis=1)  # (BLOCK_M, BLOCK_N): rank of element i
    # diag_rank[i, c] = rank of element i in column c
    match = (diag_rank[:, None, :] == src_row[None, :, None]).to(x.dtype)  # (BLOCK_M, M*REP, BLOCK_N)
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
