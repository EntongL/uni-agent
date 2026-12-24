import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(X, W, B, Out, M,
                             BM: tl.constexpr, BN: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    rows = row * BM + tl.arange(0, BM)
    x = tl.load(X + rows[:, None] * N + tl.arange(0, N)[None, :],
                mask=rows[:, None] < M, other=0.0)
    acc = tl.zeros((BM,), dtype=x.dtype)
    for c in range(0, M, BN):
        cols = c + tl.arange(0, BN)
        w = tl.load(W + cols[:, None] * N + tl.arange(0, N)[None, :],
                    mask=cols[:, None] < M, other=0.0)
        y = tl.sum(x * w, axis=1)
        bias = tl.load(B + cols, mask=cols < M, other=0.0)
        y = y + bias
        # silu
        y = y * tl.sigmoid(y)
        acc = tl.maximum(acc, y)
    tl.store(Out + rows, acc, mask=rows < M)


def _run(x, w, b):
    m, n = x.shape
    out = torch.empty((m,), device=x.device, dtype=x.dtype)
    _linear_silu_max_kernel[(1,)](x, w, b, out, m, BM=16, BN=64, N=n)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.empty((out_features, in_features))
        self.bias = torch.empty((out_features,))

    def forward(self, x):
        return _run(x, self.weight, self.bias)
