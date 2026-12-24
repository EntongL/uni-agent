import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(X, W, Bias, Out, N: tl.constexpr):
    row = tl.program_id(0)
    half = N // 2
    cols = tl.arange(0, N)
    x_row = tl.load(X + row * N + cols)
    sx = tl.sin(x_row.to(tl.float32))
    for j in range(half):
        w_j = tl.load(W + j * N + cols)
        w_jh = tl.load(W + (j + half) * N + cols)
        lv = tl.sum(sx * w_j, axis=0) + tl.load(Bias + j)
        rv = tl.sum(sx * w_jh, axis=0) + tl.load(Bias + j + half)
        result = lv * tl.sigmoid(rv)
        tl.store(Out + row * half + j, result.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1] // 2, dtype=x.dtype, device=x.device)
        _kernel[(x.shape[0],)](x, self.dense.weight, self.dense.bias, out, x.shape[1])
        return out
