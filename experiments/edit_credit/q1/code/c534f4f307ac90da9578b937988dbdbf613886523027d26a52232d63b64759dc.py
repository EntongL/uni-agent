import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(X, W, B, OUT,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    w_ptrs = W + offs_n[None, :] * K + tl.arange(0, BK)[:, None]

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

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sort_min_extract_kernel(IN, OUT, N,
                             TILE: tl.constexpr, ITERS: tl.constexpr):
    # Each program owns one row of length N (N == TILE).
    row = tl.program_id(0)
    base = IN + row * N
    obase = OUT + row * N

    # Working buffer, initialized with the input row.
    buf = tl.load(base + tl.arange(0, TILE))
    idx = tl.arange(0, TILE)

    for it in range(ITERS):
        # min value and its first index in the working buffer
        mval = tl.min(buf, axis=0)
        is_min = (buf == mval)
        # first occurrence index
        first = tl.min(tl.where(is_min, idx, TILE), axis=0)

        tl.store(obase + it, mval)

        # mark the used slot so it is ignored in the next iteration
        buf = tl.where(idx == first, tl.full((TILE,), float('inf'), tl.float32), buf)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features

        w = self.linear.weight
        b = self.linear.bias

        tanh_out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x, w, b, tanh_out, M, N, K,
                                  BM=BM, BN=BN, BK=BK)

        if N == 1:
            return tanh_out

        Nbuf = 1
        while Nbuf < N:
            Nbuf *= 2
        Nbuf = min(Nbuf, 1024)
        TILE = Nbuf
        ITERS = Nbuf

        scratch = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _sort_min_extract_kernel[(M,)](tanh_out, scratch, N, TILE=TILE, ITERS=ITERS)

        return scratch
