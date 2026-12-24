import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_2d_kernel(
    x_ptr, out_ptr,
    in_h, in_w,
    pad_w, pad_h,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # x: (1, 1, in_h, in_w) contiguous
    # out: (1, 1, out_h, out_w)
    row = tl.program_id(0)
    col = tl.program_id(1)
    # output coordinates
    src_row = row - pad_h
    src_col = col - pad_w
    in_mask = (src_row >= 0) & (src_row < in_h) & (src_col >= 0) & (src_col < in_w)
    val = tl.where(in_mask, tl.load(x_ptr + src_row * in_w + src_col), 0.0)
    tl.store(out_ptr + row * out_w + col, val)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height

    def forward(self, x):
        x = x.contiguous()
        in_h = x.shape[-2]
        in_w = x.shape[-1]
        out_h = in_h + 2 * self.pad_height
        out_w = in_w + 2 * self.pad_width
        out = torch.empty((1, 1, out_h, out_w), dtype=x.dtype, device=x.device)
        grid = (out_h, out_w)
        _zero_pad_2d_kernel[grid](
            x, out,
            in_h, in_w,
            self.pad_width, self.pad_height,
            out_h, out_w,
            BLOCK=1,
        )
        return out
