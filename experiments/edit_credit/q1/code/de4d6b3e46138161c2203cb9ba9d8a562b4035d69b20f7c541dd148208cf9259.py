import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _constpad1d_cos_kernel(
    x_ptr,
    y_ptr,
    width,
    out_width,
    pad_left,
    pad_right,
    pad_val,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK_SIZE)
    mask = off < out_width
    x_off = off - pad_left
    valid = (off >= pad_left) & (x_off < width)
    xval = tl.load(x_ptr + row * width + x_off, mask=valid, other=0.0)
    xval = tl.where(valid, xval, pad_val)
    yval = tl.cos(xval)
    tl.store(y_ptr + row * out_width + off, yval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_left = int(padding_size[0])
        self.pad_right = int(padding_size[1])
        self.pad_val = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0]
        width = x.shape[1]
        out_width = width + self.pad_left + self.pad_right
        y = torch.empty((rows, out_width), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(out_width)
        _constpad1d_cos_kernel[(rows,)](
            x, y, width, out_width, self.pad_left, self.pad_right, self.pad_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
