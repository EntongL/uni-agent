import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_kernel(
    X, W, B, OUT,
    N, K,
    stride_om, stride_on,
    stride_xm, stride_xk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < N
    mask_n = offs_n < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        x = tl.load(
            X + offs_m[None, :] * stride_om + offs_k[:, None] * stride_xk,
            mask=(offs_m[None, :] < N) & (offs_k[:, None] < K),
            other=0.0,
        )
        w = tl.load(
            W + offs_n[:, None] * stride_on + offs_k[None, :] * stride_xk,
            mask=(offs_n[:, None] < K) & (offs_k[None, :] < K),
            other=0.0,
        )
        acc += tl.dot(w, x)

    bias = tl.load(B + offs_n, mask=offs_n < K, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # GELU (erf)
    x32 = acc
    gelu = 0.5 * x32 * (1.0 + tl.erf(x32 * 0.7071067811865476))

    out = gelu.to(OUT.dtype.element_ty)
    tl.store(
        OUT + offs_m[:, None] * stride_xm + offs_n[None, :],
        out,
        mask=(offs_m[:, None] < N) & (offs_n[None, :] < K),
    )


@triton.jit
def _row_norm_kernel(
    IN, OUT,
    N, K,
    stride_in,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < K
    x = tl.load(IN + pid * stride_in + offs_n, mask=mask, other=0.0).to(tl.float32)
    ss = tl.sum(x * x)
    norm = tl.sqrt(ss)
    out = x / (norm + 1e-12)
    tl.store(
        OUT + pid * stride_in + offs_n,
        out.to(OUT.dtype.element_ty),
        mask=mask,
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.input_size = input_size
        self.embedding_dim = embedding_dim
        self.p = p
        self.weight = torch.nn.Parameter(torch.randn(embedding_dim, input_size) * 0.02)
        self.bias = torch.nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x):
        dev = x.device
        N, K = x.shape
        M = self.embedding_dim
        x2 = x.reshape(N, K).contiguous()
        w2 = self.weight.reshape(M, K).contiguous()
        b2 = self.bias.reshape(M).contiguous()
        w2 = w2.to(x2.dtype)

        out = torch.empty((N, M), device=dev, dtype=x2.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(K, BLOCK_N))
        _linear_gelu_kernel[grid](
            x2, w2, b2, out,
            N, K,
            M, 1,
            K, 1,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        normed = torch.empty_like(out)
        BLOCK_N2 = triton.next_power_of_2(M)
        _row_norm_kernel[(N,)](
            out, normed,
            N, M,
            M,
            BLOCK_N=BLOCK_N2,
            num_warps=4,
        )
        return normed
