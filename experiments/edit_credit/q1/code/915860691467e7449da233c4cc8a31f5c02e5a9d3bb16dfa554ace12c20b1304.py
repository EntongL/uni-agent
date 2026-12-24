import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, p_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Fused LeakyReLU(x, negative_slope=0.01) + parameter broadcast-add.
    # out[i] = where(x[i] > 0, x[i], 0.01 * x[i]) + p[i % in_features]
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    lr = tl.where(x > 0, x, 0.01 * x)
    p = tl.load(p_ptr + offs, mask=mask)
    out = lr + p
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        p = self.parameter
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _leaky_relu_add_kernel[grid](x, p, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
