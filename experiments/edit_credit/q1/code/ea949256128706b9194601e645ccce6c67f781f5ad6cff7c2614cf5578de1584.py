import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad_kernel(x_ptr, out_ptr, rows, cols, pad_left, pad_right, pad_value,
                          BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # x is (rows, cols) = (16, 128), row-major: x[i, j] at x_ptr + i*cols + j
    # After transpose: (cols, rows) = (128, 16)
    # After ConstantPad1d(pad_left, pad_right) on last dim: (128, 16 + pad_left + pad_right) = (128, 22)
    # out is (cols, rows + pad_left + pad_right), row-major: out[n, m] at out_ptr + n*(rows+pad_left+pad_right) + m
    # out[n, m] = x_transposed[n, m - pad_left] = x[m - pad_left, n]
    # n in [0, cols), m in [0, rows + pad_left + pad_right)
    # Valid data: m in [pad_left, pad_left + rows), then x[m - pad_left, n]
    pid = tl.program_id(0)
    out_cols_total = rows + pad_left + pad_right
    num_n_blocks = tl.cdiv(cols, BLOCK_R)
    n_block = pid // num_n_blocks
    m_block = pid % num_n_blocks

    n_start = n_block * BLOCK_R
    m_start = m_block * BLOCK_C

    n_idx = n_start + tl.arange(0, BLOCK_R)  # output row index (0..cols-1)
    m_idx = m_start + tl.arange(0, BLOCK_C)  # output col index (0..out_cols_total-1)

    # x[m - pad_left, n]: x_row = m - pad_left, x_col = n
    x_row = m_idx - pad_left  # shape (BLOCK_C,)
    x_col = n_idx             # shape (BLOCK_R,)

    # Load x[x_row, x_col] -> shape (BLOCK_C, BLOCK_R)
    x_mask = (x_row[:, None] >= 0) & (x_row[:, None] < rows) & (x_col[None, :] >= 0) & (x_col[None, :] < cols)
    x_vals = tl.load(x_ptr + x_row[:, None] * cols + x_col[None, :], mask=x_mask, other=pad_value)

    # Store to out[n, m] at out_ptr + n * out_cols_total + m
    # x_vals is (BLOCK_C, BLOCK_R) = (m_idx, n_idx)
    # We need out[n_idx, m_idx] which is out_ptr + n_idx * out_cols_total + m_idx
    # So we store x_vals[m, n] to out_ptr + n * out_cols_total + m
    # x_vals has shape (BLOCK_C, BLOCK_R) indexed by [m_idx, n_idx]
    # Store address: out_ptr + n_idx[None, :] * out_cols_total + m_idx[:, None]
    out_mask = (n_idx[None, :] < cols) & (m_idx[:, None] < out_cols_total)
    tl.store(out_ptr + n_idx[None, :] * out_cols_total + m_idx[:, None],
             x_vals, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = pad_size
        self.pad_value = pad_value

    def forward(self, x):
        rows, cols = x.shape  # (16, 128)
        pad_left, pad_right = self.pad_size
        out_cols_total = rows + pad_left + pad_right
        out_shape = (cols, out_cols_total)  # (128, 22)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_R = 32
        BLOCK_C = 32
        grid_size = ((cols + BLOCK_R - 1) // BLOCK_R) * ((out_cols_total + BLOCK_C - 1) // BLOCK_C)

        _transpose_pad_kernel[(grid_size, 1, 1)](
            x, out, rows, cols, pad_left, pad_right, self.pad_value,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )

        return out
