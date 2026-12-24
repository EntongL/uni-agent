import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim0_kernel(
    X_ptr,      # input (M, N) row-major
    S_ptr,      # output softmax (M, N) row-major
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Compute softmax over dim=0 (rows) for each column.
    Grid: (num_col_blocks,). Each program handles BLOCK_N columns, all M rows.
    """
    col_start = tl.program_id(0) * BLOCK_N
    cols = col_start + tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_M)

    mask_m = rows < M
    mask_n = cols < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load (BLOCK_M, BLOCK_N) tile
    tile = tl.load(X_ptr + rows[:, None] * N + cols[None, :],
                   mask=mask_2d, other=float('-inf'))

    # Column-wise max (over rows, axis 0)
    col_max = tl.max(tile, axis=0)  # (BLOCK_N,)

    # Subtract max, exp
    shifted = tile - col_max[None, :]
    exp_vals = tl.exp(shifted)

    # Column-wise sum
    col_sum = tl.sum(exp_vals, axis=0)  # (BLOCK_N,)

    # Softmax
    softmax_vals = exp_vals / col_sum[None, :]

    # Store
    tl.store(S_ptr + rows[:, None] * N + cols[None, :],
             softmax_vals, mask=mask_2d)


@triton.jit
def _count_nonzero_dim1_kernel(
    S_ptr,      # softmax output (M, N) row-major
    OUT_ptr,    # output (M,) int64
    M, N,
    BLOCK_N: tl.constexpr,
):
    """
    Count nonzero over dim=1 (columns) for each row.
    Grid: (M,). Each program handles one row.
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    vals = tl.load(S_ptr + row * N + cols, mask=mask, other=0.0)
    nonzero = (vals != 0).to(tl.int64)
    count = tl.sum(nonzero, axis=0)
    tl.store(OUT_ptr + row, count)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        M, N = x.shape
        device = x.device
        dtype = x.dtype

        # Softmax buffer
        s_buf = torch.empty((M, N), dtype=dtype, device=device)
        out = torch.empty((M,), dtype=torch.int64, device=device)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)

        # Kernel 1: softmax over dim=0
        num_col_blocks = triton.cdiv(N, BLOCK_N)
        _softmax_dim0_kernel[(num_col_blocks,)](
            x, s_buf, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        # Kernel 2: count nonzero over dim=1
        _count_nonzero_dim1_kernel[(M,)](
            s_buf, out, M, N,
            BLOCK_N=BLOCK_N,
        )

        return out
