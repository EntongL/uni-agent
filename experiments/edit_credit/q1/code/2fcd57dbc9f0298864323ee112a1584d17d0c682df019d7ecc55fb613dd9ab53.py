import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_reshape_kernel(
    x_ptr, out_ptr,
    in_h, in_w,
    pad_top, pad_bottom, pad_left, pad_right,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Each program handles one output row (h).
    h = tl.program_id(0)
    # output row h corresponds to input row (h - pad_top)
    in_h_idx = h - pad_top
    cols = tl.arange(0, BLOCK)
    # output col w corresponds to input col (w - pad_left)
    in_w_idx = cols - pad_left
    in_row_valid = (in_h_idx >= 0) & (in_h_idx < in_h)
    in_col_valid = (in_w_idx >= 0) & (in_w_idx < in_w)
    valid = in_row_valid & in_col_valid
    # input is (batch, 1, in_h, in_w); batch dim handled by 2D grid
    b = tl.program_id(1)
    in_offset = b * in_h * in_w + in_h_idx * in_w + in_w_idx
    vals = tl.load(x_ptr + in_offset, mask=valid, other=0.0)
    out_offset = b * out_h * out_w + h * out_w + cols
    tl.store(out_ptr + out_offset, vals, mask=(cols < out_w))


class ModelNew(nn.Module):
    def __init__(self, input_shape, pad_width, reshape_shape):
        super().__init__()
        self.pad_width = pad_width
        self.reshape_shape = reshape_shape

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        in_h = x.shape[-2]
        in_w = x.shape[-1]
        out_h = in_h + pad_top + pad_bottom
        out_w = in_w + pad_left + pad_right
        batch = x.shape[0]
        out = torch.empty((batch, out_h * out_w), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(out_w)
        grid = (out_h, batch)
        _pad_reshape_kernel[grid](
            x, out,
            in_h, in_w,
            pad_top, pad_bottom, pad_left, pad_right,
            out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
