import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_sort_kernel(X, W, B, OUT,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                             NBUF: tl.constexpr, ITERS: tl.constexpr):
    row = tl.program_id(0)

    # ---- Linear: standard tiled tl.dot over K ----
    offs_m = row * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bvec = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bvec[None, :]
    acc = tl.math.tanh(acc)

    # ---- in-kernel ascending sort of the target row via min extraction ----
    idx = tl.arange(0, NBUF)
    buf = tl.where(idx < N, acc[0, :], tl.full((NBUF,), float('inf'), tl.float32))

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

        BM = 32
        BN = 32
        BK = 32
        NBUF = 512
        ITERS = N
        _linear_tanh_sort_kernel[(M,)](x, w, b, out, M, N, K,
                                       BM=BM, BN=BN, BK=BK, NBUF=NBUF, ITERS=ITERS)
        return out
