import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_sort_kernel(X, W, B, OUT,
                             M, N, K,
                             BK: tl.constexpr,
                             NBUF: tl.constexpr, ITERS: tl.constexpr):
    row = tl.program_id(0)

    # ---- Linear (row x W) -> tanh -> full row buffer ----
    xrow = tl.load(X + row * K + tl.arange(0, BK))
    acc = tl.zeros((NBUF,), dtype=tl.float32)
    for n in range(0, N, BK):
        cols = n + tl.arange(0, BK)
        # W is (N, K); W[n:n+BK, :] is (BK, K); transpose -> (K, BK)
        wtile = tl.load(W + cols[:, None] * K + tl.arange(0, BK)[None, :])
        wtile = tl.trans(wtile)
        # xrow[:, None] is (K, 1) * (K, BK) -> (K, BK); sum over K -> (BK,)
        acc += tl.sum(xrow[:, None] * wtile, axis=0)
        # bias for this n-tile
        acc += tl.load(B + cols)

    acc = tl.math.tanh(acc)

    # pad the tail of the row buffer with +inf so they never win a min
    idx = tl.arange(0, NBUF)
    buf = tl.where(idx < N, acc, tl.full((NBUF,), float('inf'), tl.float32))

    # ---- in-kernel ascending sort via repeated min extraction ----
    for it in range(ITERS):
        mval = tl.min(buf, axis=0)
        is_min = (buf == mval)
        first = tl.min(tl.where(is_min, idx, NBUF), axis=0)
        tl.store(OUT + row * N + it, mval)
        buf = tl.where(idx == first, tl.full((NBUF,), float('inf'), tl.float32), buf)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features

        w = self.linear.weight
        b = self.linear.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BK = 32
        NBUF = 512
        ITERS = N
        _linear_tanh_sort_kernel[(M,)](x, w, b, out, M, N, K,
                                       BK=BK, NBUF=NBUF, ITERS=ITERS)
        return out
