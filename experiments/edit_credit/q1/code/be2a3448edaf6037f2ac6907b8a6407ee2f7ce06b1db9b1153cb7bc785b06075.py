import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_sort_kernel(X, W, B, OUT,
                             K: tl.constexpr, N: tl.constexpr,
                             BK: tl.constexpr):
    # One program per output row. The whole transform (Linear -> tanh ->
    # ascending sort) is done in a single kernel.
    row = tl.program_id(0)

    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + row * K + offs_k
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    # Linear row: y[n] = sum_k W[n, k] * x[k] + b[n]. Accumulate in 1-D over
    # N, stepping K in tiles of BK (avoids materialising a large 2-D tile).
    acc = tl.zeros((N,), dtype=tl.float32)
    for _k in range(0, K, BK):
        xk = tl.load(x_ptrs)                 # (BK,)
        wt = tl.load(w_ptrs)                 # (N, BK)
        acc += tl.sum(wt * xk[None, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    bvec = tl.load(B + offs_n)
    acc += bvec
    acc = tl.math.tanh(acc)                  # (N,)

    # ---- in-kernel ascending sort of the row via min extraction ----
    # A single (N,) buffer stays live; each step promotes the chosen element
    # to +inf so the next minimum is the next-smallest value.
    buf = acc
    for it in range(N):
        mval = tl.min(buf, axis=0)
        first = tl.min(tl.where(buf == mval, offs_n, N), axis=0)
        tl.store(OUT + row * N + it, mval)
        buf = tl.where(offs_n == first, tl.full((N,), float('inf'), tl.float32), buf)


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

        BK = 64
        _linear_tanh_sort_kernel[(M,)](x, w, b, out, K=K, N=N, BK=BK)
        return out
