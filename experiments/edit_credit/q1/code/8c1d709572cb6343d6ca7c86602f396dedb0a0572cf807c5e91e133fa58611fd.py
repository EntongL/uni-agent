import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, B, Out, BIAS_H, BIAS_W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = tl.num_programs(0) * BLOCK_SIZE
    x_mask = offs < total
    x = tl.load(X + offs, mask=x_mask)
    # map linear offset (b,1,h,w) -> (h,w) for the bias
    hw = offs % (BIAS_H * BIAS_W)
    bias = tl.load(B + hw, mask=x_mask)
    y = tl.cos(x) + bias
    tl.store(Out + offs, y, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        out = torch.empty_like(x)
        bias = self.bias[0]
        # x: (B, 1, H, W); bias: (1, H, W)
        B, C, H, W = x.shape
        total = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _cos_bias_kernel[grid](x, bias, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
