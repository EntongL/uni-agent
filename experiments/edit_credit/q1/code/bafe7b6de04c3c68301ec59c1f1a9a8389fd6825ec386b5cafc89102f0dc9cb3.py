import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(X + row * N + offs, mask=mask, other=0.0)
    any_bool = tl.max((vals != 0).to(tl.int32), axis=0)
    b = tl.load(Bias)
    x = any_bool.to(tl.float32) + b
    y = x * 0.5 * (1.0 + tl.math.erf(x * 0.70710678118654752440084436210485))
    y = y.to(Out.dtype.element_ty)
    tl.store(Out + row, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK_N=BLOCK_N)
        return out
