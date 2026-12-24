import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_2d_kernel(X, Bias, Out, HW, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # bias broadcasts over batch; index by position within the (H, W) plane
    b = tl.load(Bias + (offs % HW), mask=mask)
    val = tl.cos(x) + b
    tl.store(Out + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        out = torch.empty_like(x)
        H = x.shape[-2]
        W = x.shape[-1]
        HW = H * W
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _cos_bias_2d_kernel[grid](x, self.bias[0], out, HW, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
