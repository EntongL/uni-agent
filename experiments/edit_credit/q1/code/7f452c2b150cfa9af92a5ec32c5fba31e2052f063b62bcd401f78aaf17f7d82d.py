import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_sort_kernel(X, W, B, OUT,
                             K: tl.constexpr, N: tl.constexpr,
                             BK: tl.constexpr):
    # One program per output row. Each program computes tanh(W @ x_row + b)
    # as a 1-D vector of length N, then sorts that vector ascending in place
    # via repeated min extraction.
    row = tl.program_id(0)

    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + row * K + offs_k
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((N,), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs)          # (BK,)
        b = tl.load(w_ptrs)          # (N, BK)
        acc += tl.sum(b * a[None, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    bvec = tl.load(B + offs_n)
    acc += bvec
    acc = tl.math.tanh(acc)          # (N,)

    # ---- in-kernel ascending sort of the row via min extraction ----
    idx = tl.arange(0, N)
    buf = acc
    for _it in range(N):
        mval = tl.min(buf, axis=0)
        first = tl.min(tl.where(buf == mval, idx, N), axis=0)
        tl.store(OUT + row * N + _it, mval)
        buf = tl.where(idx == first, tl.full((N,), float('inf'), tl.float32), buf)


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
