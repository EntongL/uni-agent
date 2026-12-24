import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_kernel(
    X, W, B, Out,
    M, N, K,
    p,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Grid: (M // BM, N // BN). Each program computes one BM x BN tile.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # X: (M, K), W: (N, K), B: (N,)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(W + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(B + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    # GELU (exact erf)
    x = acc
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))

    # Store linear+gelu result; normalization done by a second pass.
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], gelu.to(Out.dtype.element_ty))


@triton.jit
def _normalize_kernel(
    In, Out,
    N,
    p,
    BN: tl.constexpr,
):
    # Grid: (M,). Each program normalizes one row of length N.
    pid_m = tl.program_id(0)

    row_sum = tl.zeros((1,), dtype=tl.float32)
    for n0 in range(0, N, BN):
        offs_n = n0 + tl.arange(0, BN)
        mask = offs_n < N
        v = tl.load(In + pid_m * N + offs_n, mask=mask, other=0.0).to(tl.float32)
        row_sum += tl.sum(tl.abs(v) ** p)

    denom = tl.sqrt(row_sum) if p == 2.0 else row_sum ** (1.0 / p)
    inv = 1.0 / denom

    for n0 in range(0, N, BN):
        offs_n = n0 + tl.arange(0, BN)
        mask = offs_n < N
        v = tl.load(In + pid_m * N + offs_n, mask=mask, other=0.0).to(tl.float32)
        tl.store(Out + pid_m * N + offs_n, (v * inv).to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.linear = nn.Linear(input_size, embedding_dim)
        self.gelu = nn.GELU()
        self.normalize = F.normalize
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight  # (N, K)
        bias = self.linear.bias  # (N,)
        M, K = x.shape
        N = weight.shape[0]

        inter = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM, BN, BK = 32, 32, 32
        grid1 = (M // BM, N // BN)
        _linear_gelu_kernel[grid1](
            x, weight, bias, inter,
            M, N, K,
            self.p,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _normalize_kernel[(M,)](
            inter, out,
            N,
            self.p,
            BN=128,
            num_warps=4,
        )
        return out
