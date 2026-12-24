import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gemm_kernel(
    X, W, Bias, Y,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    if EVEN_M:
        m_mask = tl.full((BM,), True, dtype=tl.int1)
    else:
        m_mask = offs_m < M

    if EVEN_N:
        n_mask = tl.full((BN,), True, dtype=tl.int1)
    else:
        n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        if EVEN_M:
            a = tl.load(x_ptrs)
        else:
            a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        if EVEN_N:
            b = tl.load(w_ptrs)
        else:
            b = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        a = tl.maximum(a, 0.0)
        a = tl.minimum(a, 1.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    if EVEN_N:
        bias = tl.load(Bias + offs_n)
    else:
        bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(y_ptrs, acc)
    else:
        ymask = m_mask[:, None] & n_mask[None, :]
        tl.store(y_ptrs, acc, mask=ymask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias
        M, K = x.shape
        N = self.out_features

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM, BN, BK = 64, 64, 32
        EVEN_M = (M % BM) == 0
        EVEN_N = (N % BN) == 0
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _clip_gemm_kernel[grid](
            x, w, b, y, M, N, K,
            BM=BM, BN=BN, BK=BK, EVEN_M=EVEN_M, EVEN_N=EVEN_N,
        )
        return y
