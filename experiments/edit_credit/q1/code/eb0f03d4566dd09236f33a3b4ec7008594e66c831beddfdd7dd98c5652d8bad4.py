import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N

    # NaN-detection -> float (0.0/1.0), then softmax over dim=1
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    total = 0.0
    for i in tl.range(0, N, BLOCK_N):
        cols = i + tl.arange(0, BLOCK_N)
        mask = cols < N
        v = tl.load(X + base + cols, mask=mask, other=0.0)
        b = tl.math.isnan(v).to(tl.float32)
        b = tl.where(mask, b, 0.0)
        acc += b
        total += tl.sum(b)

    exp = tl.exp(acc - total)
    out = exp / total

    for i in tl.range(0, N, BLOCK_N):
        cols = i + tl.arange(0, BLOCK_N)
        mask = cols < N
        e = tl.load(X + base + cols, mask=mask, other=0.0)
        b = tl.math.isnan(e).to(tl.float32)
        b = tl.where(mask, b, 0.0)
        r = tl.exp(b - total) / total
        tl.store(OUT + base + cols, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        M = x.shape[0]
        N = self.in_features
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _isnan_softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
