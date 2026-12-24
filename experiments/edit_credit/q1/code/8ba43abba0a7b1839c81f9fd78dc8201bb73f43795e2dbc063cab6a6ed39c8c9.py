import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, biasb_ptr, out_ptr, H, W, N,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    h = row % H
    mask = offs < W
    base = row * W
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    keep = (offs >= h) & mask
    x = tl.where(keep, x, 0.0)
    gelu = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    bv = tl.load(biasb_ptr + base + offs, mask=mask, other=0.0)
    out = gelu + bv
    tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        biasb = self.bias.broadcast_to(x.shape).contiguous()
        grid = (B * C * H,)
        _triu_gelu_bias_kernel[grid](x, biasb, out, H, W, x.numel(),
                                     BLOCK_SIZE=triton.next_power_of_2(W))
        return out
