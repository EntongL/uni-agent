import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(
    X, P, Y,
    N, F,
    BLOCK_SIZE: tl.constexpr,
    NEG_SLOPE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    p = tl.load(P + (offs % F), mask=mask)
    out = tl.where(x > 0, x, x * NEG_SLOPE) + p
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.parameter = nn.Parameter(torch.randn(in_features))
        self.negative_slope = 0.01

    def forward(self, x):
        x = x.contiguous()
        p = self.parameter
        y = torch.empty_like(x)
        N = x.numel()
        F = self.in_features
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _leaky_relu_add_kernel[grid](
            x, p, y, N, F,
            BLOCK_SIZE=BLOCK_SIZE,
            NEG_SLOPE=self.negative_slope,
        )
        return y
