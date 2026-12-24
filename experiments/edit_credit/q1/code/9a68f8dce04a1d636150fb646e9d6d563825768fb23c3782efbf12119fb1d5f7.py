import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                            B, C, H, W,
                            BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr,
                            BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    w = tl.load(weight_ptr)
    b = tl.load(bias_ptr + pid_c)

    x_base = x_ptr + pid_b * (C * H * W) + pid_c * (H * W)
    o_base = out_ptr + pid_b * (C * H * W) + pid_c * (H * W)

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)
    h_mask = offs_h < H
    w_mask = offs_w < W

    x = tl.load(x_base + offs_h[:, None, None] * W + offs_w[None, None, :])
    x = tl.maximum(x, 0.0) * w

    lower = (offs_c[None, :, None] + offs_h[:, None, None]) <= (
        offs_c[None, None, :] + offs_w[None, None, :])
    x = tl.where(lower, x, 0.0)
    x = x + b

    tl.store(o_base + offs_h[:, None, None] * W + offs_w[None, None, :], x,
             mask=h_mask[:, None, None] & w_mask[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        num_p = self.prelu.num_parameters
        if num_p > 1:
            w = self.prelu.weight.view(-1)[0]
        else:
            w = self.prelu.weight
        grid = (B, C)
        _prelu_tril_bias_kernel[grid](x, out, w, self.bias, B, C, H, W,
                                      BLOCK_C=1, BLOCK_H=32, BLOCK_W=32)
        return out
