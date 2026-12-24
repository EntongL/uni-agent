import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad_kernel(
    x_ptr, out_ptr,
    R, C,
    pad_left, pad_right,
    pad_value,
    BLOCK_C: tl.constexpr,
):
    # x has shape (R, C) (already transposed). Pad along last dim (C axis).
    # out shape: (R, C + pad_left + pad_right)
    # out[r, c + pad_left] = x[r, c]
    r = tl.program_id(0)
    out_cols = C + pad_left + pad_right

    for c0 in range(0, C, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_off < C
        vals = tl.load(x_ptr + r * C + c_off, mask=c_mask, other=0.0)
        tl.store(out_ptr + r * out_cols + c_off + pad_left, vals, mask=c_mask)

    for c0 in range(0, pad_left, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_off < pad_left
        tl.store(out_ptr + r * out_cols + c_off,
                 tl.full((BLOCK_C,), pad_value, x_ptr.dtype.element_ty), mask=c_mask)

    for c0 in range(C, out_cols, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_off < out_cols
        tl.store(out_ptr + r * out_cols + c_off,
                 tl.full((BLOCK_C,), pad_value, x_ptr.dtype.element_ty), mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_left = pad_size[0]
        self.pad_right = pad_size[1]
        self.pad_value = pad_value

    def forward(self, x):
        x = torch.transpose(x, self.dim1, self.dim2).contiguous()
        R, C = x.shape
        out_cols = C + self.pad_left + self.pad_right
        out = torch.empty((R, out_cols), dtype=x.dtype, device=x.device)
        grid = (R,)
        _transpose_pad_kernel[grid](
            x, out,
            R, C,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK_C=32,
        )
        return out
