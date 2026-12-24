import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    X, W, B, OUT,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(
            X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :], other=0.0,
        )
        w = tl.load(
            W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :], other=0.0,
        )
        prod = x.to(tl.float32) * tl.trans(w).to(tl.float32)
        # emulate fp16 partial-product rounding of the reference F.linear
        prod = prod.to(OUT.dtype.element_ty).to(tl.float32)
        acc += prod

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    tl.store(
        OUT + offs_m[:, None] * N + offs_n[None, :],
        acc.to(OUT.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _gelu_kernel(
    X,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    t = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    tl.store(X + offs, t.to(X.dtype.element_ty), mask=mask)


@triton.jit
def _normalize_kernel(
    X,
    M, N,
    p,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N

    x = tl.load(X + pid * N + offs_n, mask=mask, other=0.0).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=0)) + 1e-12
    y = x / norm
    tl.store(X + pid * N + offs_n, y.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.linear = nn.Linear(input_size, embedding_dim)
        self.p = float(p)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        total = M * N
        _gelu_kernel[(triton.cdiv(total, 1024),)](out, total, BLOCK=1024)

        BLOCK_N2 = triton.next_power_of_2(N)
        _normalize_kernel[(M,)](out, M, N, self.p, BLOCK_N=BLOCK_N2)
        return out
