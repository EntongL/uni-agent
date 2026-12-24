import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, bias_ptr, out_ptr, C, H, W,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    b = row // (C * H)
    c = (row // H) % C
    h = row % H
    x_ptrs = x_ptr + row * W + offs
    keep = (offs >= h) & (offs < W)
    bias_val = tl.load(bias_ptr + c * H * W)
    bias_tile = tl.broadcast_to(bias_val, (BLOCK_SIZE,))
    x = tl.load(x_ptrs, mask=(offs < W), other=0.0)
    x = tl.where(keep, x, 0.0)
    gelu = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    out = gelu + bias_tile
    tl.store(out_ptr + row * W + offs, out, mask=(offs < W))


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (B * C * H,)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, C, H, W,
                                     BLOCK_SIZE=triton.next_power_of_2(W))
        return out
