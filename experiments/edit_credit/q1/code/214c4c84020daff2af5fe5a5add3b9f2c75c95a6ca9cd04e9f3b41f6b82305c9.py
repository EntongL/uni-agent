import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Fused SiLU + expm1 elementwise kernel."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask)
    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu = x / (1.0 + tl.exp(-x))
    # expm1: exp(silu) - 1
    result = tl.exp(silu) - 1.0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)
        self.linear.reset_parameters()

    def forward(self, x):
        # Linear via F.linear (same as reference nn.Linear)
        linear_out = F.linear(x, self.linear.weight, self.linear.bias)
        out = torch.empty_like(linear_out)
        N = linear_out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](linear_out, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
