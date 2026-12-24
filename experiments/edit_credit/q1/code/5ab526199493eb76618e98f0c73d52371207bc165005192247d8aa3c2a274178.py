import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(X, W, B, Out, M,
                             BM: tl.constexpr, N: tl.constexpr, OUT: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    rows = row * BM + tl.arange(0, BM)
    x = tl.load(X + rows[:, None] * N + tl.arange(0, N)[None, :],
                mask=rows[:, None] < M, other=0.0)
    # W is (OUT, N), load full
    w = tl.load(W + tl.arange(0, OUT)[:, None] * N + tl.arange(0, N)[None, :])
    y = tl.dot(x, tl.trans(w))  # (BM, OUT)
    bias = tl.load(B + tl.arange(0, OUT))
    y = y + bias[None, :]
    y = y * tl.sigmoid(y)
    res = tl.max(y, axis=1)
    tl.store(Out + rows, res, mask=rows < M)


def _run(x, w, b):
    m, n = x.shape
    out = torch.empty((m,), device=x.device, dtype=x.dtype)
    _linear_silu_max_kernel[(1,)](x, w, b, out, m, BM=16, N=n, OUT=w.shape[0])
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
