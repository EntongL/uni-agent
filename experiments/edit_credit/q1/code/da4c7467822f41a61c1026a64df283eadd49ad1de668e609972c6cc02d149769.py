import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(X, W, B, OUT, M, N: tl.constexpr, K: tl.constexpr):
    # Each program handles one row of the output (one sample)
    row = tl.program_id(0)
    x_row = tl.load(X + row * K + tl.arange(0, K))
    # Compute dot product: x_row @ W.T
    acc = tl.zeros((N,), dtype=x_row.dtype)
    for i in range(N):
        w_row = tl.load(W + i * K + tl.arange(0, K))
        acc += x_row * w_row
    result = acc + tl.load(B + tl.arange(0, N))
    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    result = result / (1.0 + tl.exp(-result))
    # expm1: exp(x) - 1
    result = tl.exp(result) - 1.0
    tl.store(OUT + row * N + tl.arange(0, N), result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        _silu_linear_expm1_kernel[(x.shape[0],)](x, self.linear.weight, self.linear.bias, out, x.shape[0], self.in_features, self.in_features)
        return out
