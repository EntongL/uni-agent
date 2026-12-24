import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(X_ptr, P_ptr, Y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask)
    p = tl.load(P_ptr + (offs % tl.num_programs(1)), mask=mask)
    xr = tl.where(x > 0, x, 0.01 * x)
    y = xr + p
    tl.store(Y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        F = self.in_features
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE), F)
        _leaky_relu_add_kernel[grid](x, self.parameter, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
