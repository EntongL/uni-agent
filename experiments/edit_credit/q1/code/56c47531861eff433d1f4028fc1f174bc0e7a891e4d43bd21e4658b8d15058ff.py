import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad_kernel(x_ptr, out_ptr, M, N, pad_left, pad_right, pad_value,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (M, N). out is (N, M + pad_left + pad_right)
    # out[n, m + pad_left] = x[m, n]
    pid = tl.program_id(0)
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    n_block = pid // num_m_blocks
    m_block = pid % num_m_blocks

    n_start = n_block * BLOCK_N
    m_start = m_block * BLOCK_M

    n_idx = n_start + tl.arange(0, BLOCK_N)
    m_idx = m_start + tl.arange(0, BLOCK_M)

    # load x[m_idx, n_idx] -> shape (BLOCK_M, BLOCK_N)
    x_mask = (m_idx[:, None] < M) & (n_idx[None, :] < N)
    x_vals = tl.load(x_ptr + m_idx[:, None] * N + n_idx[None, :], mask=x_mask, other=0.0)

    # transpose to (BLOCK_N, BLOCK_M)
    x_t = tl.trans(x_vals)

    # store to out[n_idx, m_idx + pad_left]
    out_col = m_idx + pad_left
    out_mask = (n_idx[:, None] < N) & (out_col[None, :] < (M + pad_left + pad_right))
    tl.store(out_ptr + n_idx[:, None] * (M + pad_left + pad_right) + out_col[None, :],
             x_t, mask=out_mask)


@triton.jit
def _fill_pad_kernel(out_ptr, M, N, pad_left, pad_right, pad_value,
                     BLOCK: tl.constexpr):
    # Fill left and right padding columns of out (N, M + pad_left + pad_right)
    total_cols = M + pad_left + pad_right
    # Left pad: columns [0, pad_left) for all rows
    # Right pad: columns [M + pad_left, total_cols) for all rows
    n_idx = tl.arange(0, BLOCK)
    n_mask = n_idx < N

    # Left padding
    left_cols = tl.arange(0, BLOCK)
    left_mask = (left_cols < pad_left)
    for n in range(0, N, BLOCK):
        n_cur = n + n_idx
        n_cur_mask = n_cur < N
        vals = tl.full((BLOCK, BLOCK), pad_value, dtype=tl.float32)
        mask = n_cur_mask[:, None] & left_mask[None, :]
        tl.store(out_ptr + n_cur[:, None] * total_cols + left_cols[None, :],
                 vals, mask=mask)

    # Right padding
    right_start = M + pad_left
    right_cols = right_start + tl.arange(0, BLOCK)
    right_mask = right_cols < total_cols
    for n in range(0, N, BLOCK):
        n_cur = n + n_idx
        n_cur_mask = n_cur < N
        vals = tl.full((BLOCK, BLOCK), pad_value, dtype=tl.float32)
        mask = n_cur_mask[:, None] & right_mask[None, :]
        tl.store(out_ptr + n_cur[:, None] * total_cols + right_cols[None, :],
                 vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = pad_size
        self.pad_value = pad_value

    def forward(self, x):
        x = torch.transpose(x, self.dim1, self.dim2)
        M, N = x.shape  # x is (M, N) after transpose
        pad_left, pad_right = self.pad_size
        out_shape = (N, M + pad_left + pad_right)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)

        _transpose_pad_kernel[(grid,)](
            x, out, M, N, pad_left, pad_right, self.pad_value,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        # Fill padding regions
        BLOCK = 32
        _fill_pad_kernel[(1,)](
            out, M, N, pad_left, pad_right, self.pad_value,
            BLOCK=BLOCK,
        )

        return out
