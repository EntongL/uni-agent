import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad1d_kernel(
    x_ptr, out_ptr,
    batch, channels, length,
    pad_left, pad_right,
    pad_value,
    BLOCK: tl.constexpr,
):
    # Each program handles a (batch, channel) row over the padded length.
    row = tl.program_id(0)
    b = row // channels
    c = row % channels

    out_len = length + pad_left + pad_right

    x_row_ptr = x_ptr + (b * channels + c) * length

    for start in range(0, out_len, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < out_len

        # source position in x (before padding)
        src = offs - pad_left
        x_mask = mask & (src >= 0) & (src < length)
        vals = tl.load(x_row_ptr + src, mask=x_mask, other=0.0)
        vals = tl.rsqrt(vals)

        # pad positions become pad_value
        is_pad = mask & ((src < 0) | (src >= length))
        vals = tl.where(is_pad, tl.full((BLOCK,), pad_value, dtype=vals.dtype), vals)

        out_row_ptr = out_ptr + (b * channels + c) * out_len
        tl.store(out_row_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.pad_left = padding[0]
        self.pad_right = padding[1]
        self.pad_value = value

    def forward(self, x):
        batch, channels, length = x.shape
        out_len = length + self.pad_left + self.pad_right
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)

        grid = (batch * channels,)
        _rsqrt_pad1d_kernel[grid](
            x, out,
            batch, channels, length,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK=128,
        )
        return out
