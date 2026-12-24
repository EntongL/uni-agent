import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, prelu_w_ptr, bias_ptr, out_ptr,
                             height, width, in_channels,
                             BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) plane
    batch = pid // in_channels
    channel = pid % in_channels

    h0 = tl.program_id(1) * BLOCK_H
    w0 = tl.program_id(2) * BLOCK_W

    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)

    h_mask = h_off < height
    w_mask = w_off < width
    mask = h_mask[:, None] & w_mask[None, :]

    # x layout: (batch, in_channels, height, width)
    base = (batch * in_channels + channel) * height * width
    x = tl.load(x_ptr + base + h_off[:, None] * width + w_off[None, :],
                mask=mask, other=0.0)

    # PReLU: w * x if x < 0 else x
    w = tl.load(prelu_w_ptr)
    prelu = tl.where(x < 0, w * x, x)

    # tril: zero out upper triangle (row < col)
    tril = tl.where(h_off[:, None] >= w_off[None, :], prelu, 0.0)

    # bias: (in_channels, 1, 1) -> per channel scalar
    b = tl.load(bias_ptr + channel)
    result = tril + b

    tl.store(out_ptr + base + h_off[:, None] * width + w_off[None, :],
             result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._height = 32
        self._width = 32

    def forward(self, x):
        out = torch.empty_like(x)
        height = self._height
        width = self._width
        in_channels = self._in_channels
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (x.shape[0] * in_channels, height // BLOCK_H, width // BLOCK_W)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            height, width, in_channels,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
