import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(X, W, B, Out, M,
                             N: tl.constexpr, OUT: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    x = tl.load(X + row * N + tl.arange(0, N))
    w = tl.load(W + tl.arange(0, OUT)[:, None] * N + tl.arange(0, N)[None, :])
    y = tl.sum(w * x[None, :], axis=1)
    bias = tl.load(B + tl.arange(0, OUT))
    y = y + bias
    y = y * tl.sigmoid(y)
    res = tl.max(y, axis=0)
    tl.store(Out + row, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        m, n = x.shape
        out = torch.empty((m,), device=x.device, dtype=x.dtype)
        _linear_silu_max_kernel[(m,)](
            x, self.linear.weight, self.linear.bias, out, m,
            N=n, OUT=self.linear.out_features)
        return out
