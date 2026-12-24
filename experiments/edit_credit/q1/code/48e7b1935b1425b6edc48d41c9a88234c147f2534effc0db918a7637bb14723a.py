import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad_kernel(
    x_ptr,
    out_ptr,
    num_channels,
    length,
    pad_left,
    pad_right,
    value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // num_channels
    ch = pid % num_channels

    out_base = out_ptr + (row * num_channels + ch) * (length + pad_left + pad_right)

    # left padding
    left_off = tl.arange(0, BLOCK)
    left_mask = left_off < pad_left
    tl.store(out_base + left_off, tl.full([BLOCK], value, dtype=x_ptr.dtype.element_ty), mask=left_mask)

    # middle: rsqrt of x
    for start in range(0, length, BLOCK):
        off = start + tl.arange(0, BLOCK)
        mask = off < length
        x = tl.load(x_ptr + (row * num_channels + ch) * length + off, mask=mask, other=1.0)
        y = tl.math.rsqrt(x)
        tl.store(out_base + pad_left + off, y, mask=mask)

    # right padding
    right_off = tl.arange(0, BLOCK)
    right_mask = right_off < pad_right
    tl.store(out_base + pad_left + length + right_off, tl.full([BLOCK], value, dtype=x_ptr.dtype.element_ty), mask=right_mask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.padding = tuple(padding)
        self.value = value

    def forward(self, x):
        batch, channels, length = x.shape
        pad_left, pad_right = self.padding
        out = torch.empty((batch, channels, length + pad_left + pad_right), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (batch * channels,)
        _rsqrt_pad_kernel[grid](
            x,
            out,
            channels,
            length,
            pad_left,
            pad_right,
            self.value,
            BLOCK=BLOCK,
        )
        return out
