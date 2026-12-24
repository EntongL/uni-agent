import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(X_ptr, P_ptr, OUT_ptr, M, N, BLOCK_SIZE: tl.constexpr, SLOPE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // N
    col = offs % N
    mask = offs < (M * N)
    x = tl.load(X_ptr + offs, mask=mask)
    p = tl.load(P_ptr + col, mask=mask)
    lr = tl.where(x >= 0, x, SLOPE * x)
    out = lr + p
    tl.store(OUT_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _leaky_relu_add_kernel[grid](x, self.parameter, out, M, N, BLOCK_SIZE=BLOCK_SIZE, SLOPE=0.01)
        return out
