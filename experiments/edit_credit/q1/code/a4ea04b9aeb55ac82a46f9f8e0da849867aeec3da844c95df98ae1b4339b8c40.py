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
    BLOCK_N: tl.constexpr,
):
    # x has original shape (M, N). Reference: transpose(0,1) -> (N, M),
    # then ConstantPad1d pads last dim (the M axis) by pad_left/pad_right.
    # out shape: (N, M + pad_left + pad_right)
    # out[n, m + pad_left] = x[m, n]
    n = tl.program_id(0)
    out_cols = M + pad_left + pad_right

    for m0 in range(0, M, BLOCK_N):
        m_off = m0 + tl.arange(0, BLOCK_N)
        m_mask = m_off < M
        vals = tl.load(x_ptr + m_off * N + n, mask=m_mask, other=0.0)
        tl.store(out_ptr + n * out_cols + m_off + pad_left, vals, mask=m_mask)

    for c0 in range(0, pad_left, BLOCK_N):
        c_off = c0 + tl.arange(0, BLOCK_N)
        c_mask = c_off < pad_left
        tl.store(out_ptr + n * out_cols + c_off,
                 tl.full((BLOCK_N,), pad_value, x_ptr.dtype.element_ty), mask=c_mask)

    for c0 in range(M, out_cols, BLOCK_N):
        c_off = c0 + tl.arange(0, BLOCK_N)
        c_mask = c_off < out_cols
        tl.store(out_ptr + n * out_cols + c_off,
                 tl.full((BLOCK_N,), pad_value, x_ptr.dtype.element_ty), mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_left = pad_size[0]
        self.pad_right = pad_size[1]
        self.pad_value = pad_value

    def forward(self, x):
        M, N = x.shape  # original (16, 128)
        out_rows = N
        out_cols = M + self.pad_left + self.pad_right
        out = torch.empty((out_rows, out_cols), dtype=x.dtype, device=x.device)
        grid = (out_rows,)
        _transpose_pad_kernel[grid](
            x, out,
            M, N,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK_N=32,
        )
        return out
