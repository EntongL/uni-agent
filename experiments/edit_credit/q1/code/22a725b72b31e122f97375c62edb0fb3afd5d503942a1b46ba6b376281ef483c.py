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

    # ---- Linear: masked full-N elementwise dot, no in-loop accumulate ----
    kcols = tl.arange(0, BK)
    ncols = tl.arange(0, NBUF)
    xrow = tl.load(X + row * K + kcols)
    wt = tl.load(W + ncols[:, None] * K + kcols[None, :],
                 mask=ncols[:, None] < N, other=0.0)
    # wt (NBUF, K) * xrow (K,) -> (NBUF, K); sum over K -> (NBUF,)
    acc = tl.sum(wt * xrow[None, :], axis=1)
    acc += tl.load(B + ncols, mask=ncols < N, other=0.0)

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

        BK = 1024
        NBUF = 512
        ITERS = N
        _linear_tanh_sort_kernel[(M,)](x, w, b, out, M, N, K,
                                       BK=BK, NBUF=NBUF, ITERS=ITERS)
        return out
