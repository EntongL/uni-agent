import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    X,          # contiguous [M, K] input (row-major)
    W,          # contiguous [N, K] nn.Linear weight (row-major)
    B,          # [N] bias
    OUT,        # contiguous [M, N] output buffer
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M

    # Row-major strides are K; the linear contraction x @ W^T is dot(X[m,k], W[n,k]).
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs).to(tl.float32)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BK
        w_ptrs += BK

    # bias: [BN] broadcast across the BM rows (standard tl.sum-style pattern).
    b = tl.load(B + offs_n).to(tl.float32)
    acc = acc + b[None, :]

    # elu
    y = tl.where(acc > 0.0, acc, tl.exp(acc) - 1.0)
    # hardshrink (lambda 0.5)
    y = tl.where(tl.abs(y) > 0.5, y, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(OUT.dtype.element_ty), mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        N = w.shape[0]
        K = x.shape[-1]
        M = x.numel() // K

        # Robust contiguous fp32 [M, K] regardless of x's dtype/stride.
        X = x.contiguous().to(torch.float32).view(M, K)
        W = w.contiguous().to(torch.float32).view(N, K)
        B = b.contiguous().to(torch.float32).view(N)

        # Independent contiguous [M, N] fp32 buffer (Linear-idiom output shape,
        # dtype fp32 == the reference's native output dtype), written by the
        # Triton kernel; returned directly so no reshape of the buffer is needed.
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        OUT = out.view(M, N)

        BM = triton.next_power_of_2(M)
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_hardshrink_kernel[grid](
            X, W, B, OUT, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
