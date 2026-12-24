import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             num_h, num_w, num_c, num_b,
                             BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, channel, h-tile) block across full width
    h_tile = pid // (num_c * num_b)
    rem = pid % (num_c * num_b)
    c = rem // num_b
    b = rem % num_b
    h0 = h_tile * BLOCK_H
    h = h0 + tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    base = b * num_c * num_h * num_w + c * num_h * num_w
    x = tl.load(x_ptr + base + h[:, None] * num_w + w[None, :])
    weight = tl.load(weight_ptr)
    y = tl.where(x > 0, x, x * weight)
    mask = h[:, None] >= w[None, :]
    y = tl.where(mask, y, 0.0)
    bias = tl.load(bias_ptr + c)
    y = y + bias
    tl.store(out_ptr + base + h[:, None] * num_w + w[None, :], y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        num_b, num_c, num_h, num_w = x.shape
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (num_b * num_c * (num_h // BLOCK_H),)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            num_h, num_w, num_c, num_b,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
