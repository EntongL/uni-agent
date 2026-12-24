import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_count_kernel(
    X_ptr,      # input (M, N) row-major
    OUT_ptr,    # output (M,) int64
    M, N,
    BLOCK_M: tl.constexpr,   # power of 2 >= M
    BLOCK_N: tl.constexpr,   # power of 2, column tile size
):
    """
    Fused kernel: softmax over dim=0, then count_nonzero over dim=1.
    Grid: (M,). Each program handles one row i.
    """
    i = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    total_count = tl.zeros((), dtype=tl.int64)

    for j_start in range(0, N, BLOCK_N):
        cols = j_start + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        row_mask = rows < M
        mask_2d = row_mask[:, None] & col_mask[None, :]

        # tile[r, c] = x[r, j_start + c]
        tile = tl.load(X_ptr + rows[:, None] * N + cols[None, :],
                       mask=mask_2d, other=float('-inf'))

        # Column-wise softmax over rows (axis=0)
        col_max = tl.max(tile, axis=0)
        exp_tile = tl.exp(tile - col_max[None, :])
        col_sum = tl.sum(exp_tile, axis=0)

        # Extract row i's softmax values
        row_sel = (rows == i).to(tile.dtype)
        row_exp = tl.sum(exp_tile * row_sel[:, None], axis=0)
        row_softmax = row_exp / col_sum

        # Count nonzero
        nz = ((row_softmax != 0) & col_mask).to(tl.int64)
        total_count += tl.sum(nz, axis=0)

    tl.store(OUT_ptr + i, total_count)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int64, device=x.device)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = min(triton.next_power_of_2(N), 128)

        _fused_softmax_count_kernel[(M,)](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
