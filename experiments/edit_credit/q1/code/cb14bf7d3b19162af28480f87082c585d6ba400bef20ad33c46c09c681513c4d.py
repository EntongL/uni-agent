import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(X, W, B, Out, N, M,
                             BM: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= M:
        return
    rows = row * BM + tl.arange(0, BM)
    cols = col * BN + tl.arange(0, BN)
    x = tl.load(X + rows[:, None] * N + tl.arange(0, N)[None, :],
                mask=rows[:, None] < M, other=0.0)
    w = tl.load(W + cols[:, None] * N + tl.arange(0, N)[None, :],
                mask=cols[:, None] < M, other=0.0)
    y = tl.dot(x, tl.trans(w))
    bias = tl.load(B + cols, mask=cols < M, other=0.0)
    y = y + bias[None, :]
    # silu
    y = y * tl.sigmoid(y)
    # max over columns
    res = tl.max(y, axis=1)
    tl.store(Out + rows, res, mask=rows < M)


def _run(x, w, b):
    m, n = x.shape
    out = torch.empty((m,), device=x.device, dtype=x.dtype)
    grid = (1, 1)
    _linear_silu_max_kernel[(1, 1)](x, w, b, out, n, m, BM=16, BN=64)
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
