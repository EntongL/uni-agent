import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad_kernel(
    x_ptr, out_ptr,
    M, N,
    pad_left, pad_right,
    pad_value,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # x has shape (M, N). We transpose to (N, M) then pad along the last
    # dim (the M axis) by pad_left on the left and pad_right on the right.
    # Output shape: (N, M + pad_left + pad_right).
    # out[n, m + pad_left] = x[m, n]
    pid = tl.program_id(0)
    n = pid  # one program per row of the transposed output

    out_cols = M + pad_left + pad_right
    for m0 in range(0, M, BLOCK_M):
        m_off = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_off < M
        vals = tl.load(x_ptr + m_off * N + n, mask=m_mask, other=0.0)
        out_col = m_off + pad_left
        tl.store(out_ptr + n * out_cols + out_col, vals, mask=m_mask)

    # zero-fill the left pad region
    for c0 in range(0, pad_left, BLOCK_N):
        c_off = c0 + tl.arange(0, BLOCK_N)
        c_mask = c_off < pad_left
        tl.store(out_ptr + n * out_cols + c_off, tl.full((BLOCK_N,), pad_value, x_ptr.dtype.element_ty), mask=c_mask)

    # zero-fill the right pad region
    for c0 in range(M, out_cols, BLOCK_N):
        c_off = c0 + tl.arange(0, BLOCK_N)
        c_mask = c_off < out_cols
        tl.store(out_ptr + n * out_cols + c_off, tl.full((BLOCK_N,), pad_value, x_ptr.dtype.element_ty), mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_left = pad_size[0]
        self.pad_right = pad_size[1]
        self.pad_value = pad_value

    def forward(self, x):
        x = torch.transpose(x, self.dim1, self.dim2)
        M, N = x.shape  # after transpose: (N, M) where original was (M, N)
        # x is (rows, cols) = (M, N); transposed output rows = N, cols = M
        out_rows = N
        out_cols = M + self.pad_left + self.pad_right
        out = torch.empty((out_rows, out_cols), dtype=x.dtype, device=x.device)
        grid = (out_rows,)
        _transpose_pad_kernel[grid](
            x, out,
            M, N,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK_M=32,
            BLOCK_N=32,
        )
        return out
