import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(X, W, B, OUT, M, N: tl.constexpr, K: tl.constexpr):
    # X: (M, K), W: (N, K), B: (N,), OUT: (M, N)
    # OUT = expm1(silu(X @ W.T + B))
    row_start = tl.program_id(0) * 32
    if row_start >= M:
        return
    rows = row_start + tl.arange(0, 32)
    row_mask = rows < M
    x_tile = tl.load(X + rows[:, None] * K + tl.arange(0, K)[None, :], mask=row_mask[:, None], other=0)
    # W is (N, K), we need X @ W.T -> (32, N)
    w_tile = tl.load(W + tl.arange(0, N)[:, None] * K + tl.arange(0, K)[None, :])
    result = tl.dot(x_tile, tl.trans(w_tile))
    bias = tl.load(B + tl.arange(0, N))
    result = result + bias[None, :]
    # SiLU: x * sigmoid(x)
    result = result / (1.0 + tl.exp(-result))
    # expm1
    result = tl.exp(result) - 1.0
    tl.store(OUT + rows[:, None] * N + tl.arange(0, N)[None, :], result, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (x.shape[0] // 32,)
        _silu_linear_expm1_kernel[grid](x, self.linear.weight, self.linear.bias, out, x.shape[0], self.in_features, self.in_features)
        return out
