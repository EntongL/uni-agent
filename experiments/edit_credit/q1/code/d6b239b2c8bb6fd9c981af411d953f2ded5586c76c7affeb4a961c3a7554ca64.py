import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_pad_kernel(x, out,
                    batch_size, channels, width, out_width,
                    pad_left, pad_right, value,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # batch * channels + channel
    b = row // channels
    c = row % channels
    # output width positions
    block_start = tl.program_id(1) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < out_width
    # source index in x
    src = offsets - pad_left
    valid = mask & (src >= 0) & (src < width)
    x_val = tl.load(x + (b * channels + c) * width + src, mask=valid)
    y = tl.log(x_val)
    # where not valid, use pad value
    y = tl.where(valid, y, value)
    tl.store(out + (b * channels + c) * out_width + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.pad_left = padding[0]
        self.pad_right = padding[1]
        self.value = value

    def forward(self, x):
        batch_size, channels, width = x.shape
        out_width = width + self.pad_left + self.pad_right
        out = torch.empty((batch_size, channels, out_width), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (batch_size * channels, triton.cdiv(out_width, BLOCK_SIZE))
        _log_pad_kernel[grid](x, out,
                              batch_size, channels, width, out_width,
                              self.pad_left, self.pad_right, self.value,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
