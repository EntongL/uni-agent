import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_softplus_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    stride_om, stride_on,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr, EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # x is [M, K]: x[m, k] = x_ptr + m*stride_xm + k*stride_xk
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # w is [N, K]: w[n, k] = w_ptr + n*stride_wn + k*stride_wk
    # w_tile is [BK, BN]; element [k, n] must read w[n, k]
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        if EVEN_M and EVEN_K:
            x_tile = tl.load(x_ptrs)
        elif EVEN_K:
            x_tile = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        else:
            x_tile = tl.load(x_ptrs,
                             mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                             other=0.0)
        if EVEN_N and EVEN_K:
            w_tile = tl.load(w_ptrs)
        elif EVEN_K:
            w_tile = tl.load(w_ptrs, mask=offs_n[None, :] < N, other=0.0)
        else:
            w_tile = tl.load(w_ptrs,
                             mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                             other=0.0)
        acc = tl.dot(x_tile, w_tile, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    if EVEN_N:
        bias = tl.load(b_ptr + offs_n)
    else:
        bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    # torch.maximum(linear, 0) then nn.Softplus(beta=1, threshold=20)
    acc = tl.maximum(acc, 0.0)
    acc = tl.where(
        acc > 20.0,
        acc,
        tl.log(1.0 + tl.exp(acc)),
    )

    y_ptrs = y_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    if EVEN_M and EVEN_N:
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty))
    else:
        tl.store(y_ptrs, acc.to(y_ptr.element_ty),
                 mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()

    def forward(self, x):
        lin = self.linear1
        K = lin.in_features
        N = lin.out_features
        x2 = x.reshape(-1, K)
        M = x2.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x2.dtype)

        BM = 64
        BN = 64
        BK = 32
        EVEN_M = (M % BM) == 0
        EVEN_N = (N % BN) == 0
        EVEN_K = (K % BK) == 0

        _linear_clamp_softplus_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x2, lin.weight, lin.bias, y,
            M, N, K,
            y.stride(0), y.stride(1),
            x2.stride(0), x2.stride(1),
            lin.weight.stride(0), lin.weight.stride(1),
            BM=BM, BN=BN, BK=BK,
            EVEN_M=EVEN_M, EVEN_N=EVEN_N, EVEN_K=EVEN_K,
        )
        return y.reshape(*x.shape[:-1], N)
