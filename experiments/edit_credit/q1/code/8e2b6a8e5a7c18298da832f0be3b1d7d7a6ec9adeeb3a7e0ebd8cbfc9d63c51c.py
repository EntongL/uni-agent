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
def _radix_sort_kernel(IN, OUT, N,
                       TILE: tl.constexpr, ITERS: tl.constexpr):
    # Each program owns one row of length N (N == TILE).
    row = tl.program_id(0)
    base = IN + row * N

    keys = tl.load(base + tl.arange(0, TILE))
    # float32 -> order-preserving uint32 key
    raw = keys.to(tl.uint32, bitcast=True)
    kkey = tl.where(raw & (1 << 31) == 0, raw | (1 << 31), raw ^ (1 << 31))

    for _ in range(ITERS):
        # rank[i] = number of elements strictly less than i
        less = (kkey[None, :] < kkey[:, None]).to(tl.int32)
        rank = tl.sum(less, axis=1)
        # scatter into a new buffer
        tl.store(OUT + row * N + rank, keys)
        # read back as the next iteration's working set
        keys = tl.load(OUT + row * N + tl.arange(0, TILE))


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
        ITERS = max(2, Nbuf.bit_length())

        scratch = torch.empty((M, TILE), device=x.device, dtype=x.dtype)
        _radix_sort_kernel[(M,)](tanh_out, scratch, N, TILE=TILE, ITERS=ITERS)

        return scratch[:, :N]
