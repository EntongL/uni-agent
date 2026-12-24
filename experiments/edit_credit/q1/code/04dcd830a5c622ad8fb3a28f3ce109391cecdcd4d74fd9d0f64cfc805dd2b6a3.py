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
    BLOCK: tl.constexpr,
):
    # x original shape (M, N). out shape (N, M + pad_left + pad_right).
    # out[n, m + pad_left] = x[m, n]; pad regions = pad_value.
    n = tl.program_id(0)
    out_cols = M + pad_left + pad_right

    # data region: cols [pad_left, pad_left + M)
    for m0 in range(0, M, BLOCK):
        m_off = m0 + tl.arange(0, BLOCK)
        m_mask = m_off < M
        vals = tl.load(x_ptr + m_off * N + n, mask=m_mask, other=0.0)
        tl.store(out_ptr + n * out_cols + m_off + pad_left, vals, mask=m_mask)

    # left pad: cols [0, pad_left)
    for c0 in range(0, pad_left, BLOCK):
        c_off = c0 + tl.arange(0, BLOCK)
        c_mask = c_off < pad_left
        tl.store(out_ptr + n * out_cols + c_off,
                 tl.full((BLOCK,), pad_value, dtype=x_ptr.dtype.element_ty), mask=c_mask)

    # right pad: cols [M + pad_left, out_cols)
    for c0 in range(M + pad_left, out_cols, BLOCK):
        c_off = c0 + tl.arange(0, BLOCK)
        c_mask = c_off < out_cols
        tl.store(out_ptr + n * out_cols + c_off,
                 tl.full((BLOCK,), pad_value, dtype=x_ptr.dtype.element_ty), mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_left = pad_size[0]
        self.pad_right = pad_size[1]
        self.pad_value = pad_value

    def forward(self, x):
        M, N = x.shape
        out_rows = N
        out_cols = M + self.pad_left + self.pad_right
        out = torch.empty((out_rows, out_cols), dtype=x.dtype, device=x.device)
        grid = (out_rows,)
        _transpose_pad_kernel[grid](
            x, out,
            M, N,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK=32,
        )
        return out
