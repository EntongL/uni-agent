import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_sub_kernel(x, bias, out,
                           batch_size, in_channels, H, W,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # row indexes over batch_size * in_channels * H
    # We flatten spatial W into the inner loop.
    # Determine b, c, h from row
    # row = (b * in_channels + c) * H + h
    bh = row // H
    h = row % H
    c = bh % in_channels
    b = bh // in_channels

    base = ((b * in_channels + c) * H + h) * W
    bias_val = tl.load(bias + c)

    for block_start in tl.range(0, W, BLOCK_SIZE):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < W
        x_val = tl.load(x + base + offsets, mask=mask)
        y = tl.where(x_val > 0, x_val, x_val * 0.01)
        y = y - bias_val - 1.0
        tl.store(out + base + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels

    def forward(self, x):
        batch_size, in_channels, H, W = x.shape
        out = torch.empty_like(x)
        rows = batch_size * in_channels * H
        _leaky_relu_sub_kernel[(rows,)](
            x, self.bias, out,
            batch_size, in_channels, H, W,
            BLOCK_SIZE=1024,
        )
        return out
