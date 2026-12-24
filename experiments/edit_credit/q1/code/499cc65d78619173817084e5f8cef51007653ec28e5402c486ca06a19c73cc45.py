import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_add_bias_kernel(X, BIAS, OUT,
                         N, HW,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    b = offs // HW
    hw = offs % HW
    x = tl.load(X + offs, mask=mask)
    bias = tl.load(BIAS + hw, mask=mask)
    y = tl.cos(x) + bias
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        HW = H * W
        out = torch.empty_like(x)
        x = x.contiguous()
        bias = self.bias[0].contiguous()
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _cos_add_bias_kernel[grid](x, bias, out, N, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
