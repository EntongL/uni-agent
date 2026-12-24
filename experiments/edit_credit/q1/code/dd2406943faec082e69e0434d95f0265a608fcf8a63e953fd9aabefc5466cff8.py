import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             num_h, num_w, num_c,
                             BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (channel, h-tile) block across full width
    h_tile = pid // num_c
    c = pid % num_c
    h0 = h_tile * BLOCK_H
    h = h0 + tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    # load x tile: shape [BLOCK_H, BLOCK_W]
    x = tl.load(x_ptr + c * num_h * num_w + h[:, None] * num_w + w[None, :])
    # prelu
    weight = tl.load(weight_ptr)
    y = tl.where(x > 0, x, x * weight)
    # tril: zero out upper triangle (row < col)
    mask = h[:, None] >= w[None, :]
    y = tl.where(mask, y, 0.0)
    # add bias (per channel)
    bias = tl.load(bias_ptr + c)
    y = y + bias
    tl.store(out_ptr + c * num_h * num_w + h[:, None] * num_w + w[None, :], y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        num_c, num_h, num_w = x.shape
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (num_c * (num_h // BLOCK_H),)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            num_h, num_w, num_c,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
