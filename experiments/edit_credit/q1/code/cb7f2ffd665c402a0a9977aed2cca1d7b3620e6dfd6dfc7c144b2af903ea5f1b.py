import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, M, N, R,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    # Load the full column (M x N) so we can sort along dim 0.
    # M is the number of rows; we process all rows for this column tile.
    # We load the whole M x BLOCK_N tile.
    rows = tl.arange(0, BLOCK_M)
    x = tl.load(x_ptr + rows[:, None] * N + offs_n[None, :],
                mask=(rows[:, None] < M) & n_mask[None, :], other=0.0)
    # Sort along the row axis (dim 0) using a simple approach:
    # Compute, for each element, its rank among the column values.
    # For each element x[i], count how many elements are smaller,
    # plus a tie-break by index for stability.
    # x shape: (BLOCK_M, BLOCK_N)
    # We need the sorted order of each column.
    # rank[i] = number of j where x[j] < x[i], or (x[j] == x[i] and j < i)
    # Compute pairwise: for element at row i, compare with all rows j.
    # diff: x[j] < x[i]  ->  (x[j, :] < x[i, :]) over j
    # This is O(M^2 * N) which for M=64, N=128 is fine.
    # less: (BLOCK_M, BLOCK_M, BLOCK_N) - too large? 64*64*128 = 524288, ok
    less = (x[None, :, :] < x[:, None, :])  # [i, j, n]: x[j,n] < x[i,n]
    # tie-break: j < i for equal values
    tie = (rows[None, :] < rows[:, None]) & (x[None, :, :] == x[:, None, :])
    rank = tl.sum((less | tie).to(tl.int32), axis=1)  # (BLOCK_M, BLOCK_N)
    # Now scatter: out_row for input row i is rank[i]
    # We want out[rank[i], n] = x[i, n]
    # Use a store with computed row index.
    # out index: rank[i, n] * N + n
    out_rows = rank  # (BLOCK_M, BLOCK_N)
    # Write to output at position (out_row, n) but we need to account for
    # the fact that this is only one column tile. Actually we process the
    # full N here if BLOCK_N >= N. Let's just do full N in one block.
    # Store: out[out_rows, offs_n] = x
    tl.store(out_ptr + out_rows * N + offs_n[None, :], x,
             mask=(rows[:, None] < M) & n_mask[None, :])


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr, M, N, R,
    BLOCK_N: tl.constexpr,
):
    # x is (M, N) sorted. Output is (M*R, N).
    # out[i*R + k, n] = x[i, n] for k in [0, R)
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    out_rows = tl.arange(0, BLOCK_N)  # reuse for row indexing
    # Each program handles one output row
    out_row = pid
    src_row = out_row // R
    x = tl.load(x_ptr + src_row * N + offs_n, mask=n_mask, other=0.0)
    tl.store(out_ptr + out_row * N + offs_n, x, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        sorted_x = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        _sort_repeat_interleave_kernel[(1,)](
            x, sorted_x, M, N, R,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        _repeat_interleave_kernel[(M * R,)](
            sorted_x, out, M, N, R,
            BLOCK_N=BLOCK_N,
        )
        return out
