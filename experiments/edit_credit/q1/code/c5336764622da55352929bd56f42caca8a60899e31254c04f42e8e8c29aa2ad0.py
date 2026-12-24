import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad_kernel(
    x_ptr,
    out_ptr,
    total,          # total input elements (batch*channels*length)
    batch_size,
    channels,
    length,
    out_length,     # length + pad_left + pad_right
    pad_left,
    pad_value,
    BLOCK: tl.constexpr,
):
    # Each program handles a contiguous tile of the *output* length dimension
    # for one (batch, channel) row.
    pid = tl.program_id(0)
    # total output rows = batch_size * channels
    row = pid // out_length
    col = pid % out_length
    if row >= batch_size * channels:
        return

    b = row // channels
    c = row % channels

    # input row offset
    in_row = (b * channels + c) * length
    out_row = (b * channels + c) * out_length

    for i in tl.range(0, out_length, BLOCK):
        cols = i + tl.arange(0, BLOCK)
        mask = cols < out_length
        src = cols - pad_left
        in_mask = mask & (src >= 0) & (src < length)
        x = tl.load(x_ptr + in_row + src, mask=in_mask, other=0.0)
        val = tl.math.rsqrt(x)
        val = tl.where(in_mask, val, pad_value)
        tl.store(out_ptr + out_row + cols, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.pad_left = padding[0]
        self.pad_right = padding[1]
        self.value = value

    def forward(self, x):
        batch_size, channels, length = x.shape
        out_length = length + self.pad_left + self.pad_right
        out = torch.empty(
            (batch_size, channels, out_length),
            device=x.device,
            dtype=x.dtype,
        )
        BLOCK = 64
        grid = (batch_size * channels * out_length,)
        _rsqrt_pad_kernel[grid](
            x,
            out,
            batch_size * channels * length,
            batch_size,
            channels,
            length,
            out_length,
            self.pad_left,
            self.value,
            BLOCK=BLOCK,
        )
        return out
