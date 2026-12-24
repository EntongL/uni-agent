import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(X, W, B, OUT, M):
    # X: (M, 64), W: (64, 64), B: (64,), OUT: (M, 64)
    # OUT = expm1(silu(X @ W.T + B))
    row = tl.program_id(0)
    k_off = tl.arange(0, 64)
    x_row = tl.load(X + row * 64 + k_off)
    # W is (64, 64), we need sum over k of x_row[k] * W[j, k] for each j
    # Load W as (64, 64) and compute
    w = tl.load(W + tl.arange(0, 64)[:, None] * 64 + k_off[None, :])
    result = tl.sum(x_row[None, :] * w, axis=1)
    bias = tl.load(B + tl.arange(0, 64))
    result = result + bias
    # SiLU: x * sigmoid(x)
    result = result / (1.0 + tl.exp(-result))
    # expm1
    result = tl.exp(result) - 1.0
    tl.store(OUT + row * 64 + tl.arange(0, 64), result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        _silu_linear_expm1_kernel[(x.shape[0],)](x, self.linear.weight, self.linear.bias, out, x.shape[0])
        return out
