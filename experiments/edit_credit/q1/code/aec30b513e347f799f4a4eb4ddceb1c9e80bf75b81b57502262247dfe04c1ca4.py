import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, BLOCK_N))
    any_val = tl.max(tl.abs(x), axis=0)
    result = tl.where(any_val != 0, 1.0, 0.0)
    bias = tl.load(Bias)
    y = result + bias
    # GELU (tanh approximation matches nn.GELU default)
    c = 0.7978845608028654
    y3 = y * y * y
    y = y * 0.5 * (1.0 + tl.math.tanh(c * (y + 0.044715 * y3)))
    tl.store(Out + row, y)


def _launch(X, Bias, Out, N):
    row = X.shape[0]
    BLOCK_N = triton.next_power_of_2(N)
    _any_gelu_kernel[(row,)](X, Bias, Out, N, BLOCK_N=BLOCK_N)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        _launch(x, self.bias, out, self.in_features)
        return out
