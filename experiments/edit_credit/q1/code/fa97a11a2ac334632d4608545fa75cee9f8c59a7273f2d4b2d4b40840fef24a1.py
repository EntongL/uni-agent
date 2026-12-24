import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, Bias, Out, HW, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE
    offs = col0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    x = tl.load(X + row * HW + offs, mask=mask)
    b = tl.load(Bias + offs, mask=mask)
    y = tl.cos(x) + b
    tl.store(Out + row * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        bias = self.bias[0]  # (1, H, W)

        def grid(meta):
            return (B * C, triton.cdiv(HW, meta['BLOCK_SIZE']))

        _cos_bias_kernel[grid](x, bias, out, HW, BLOCK_SIZE=128)
        return out
