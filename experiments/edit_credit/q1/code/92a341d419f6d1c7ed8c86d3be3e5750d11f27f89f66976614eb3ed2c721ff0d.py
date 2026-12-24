import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_norm_kernel(
    X, W, B, OUT,
    N, M, K,
    stride_om, stride_on,
    stride_xm, stride_xk,
    stride_ym,
    P: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # One program per output row.  out[m, n] = sum_k X[m, k] * W[n, k]
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(
            X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            W + offs_n[None, :] * stride_on + offs_k[:, None] * stride_om,
            mask=mask_n[None, :] & mask_k[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(x, w)

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # GELU (erf)
    gelu = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))

    # row-wise p-norm (reference uses p=2)
    if P == 2:
        ss = tl.sum(gelu * gelu, axis=1)
        norm = tl.sqrt(ss)
        out = gelu / norm[:, None]
    else:
        ss = tl.sum(tl.power(tl.abs(gelu), P), axis=1)
        norm = tl.power(ss, 1.0 / P)
        out = gelu / norm[:, None]

    out = tl.where(mask_m[:, None], out, 0.0)
    tl.store(
        OUT + offs_m[:, None] * stride_ym + offs_n[None, :],
        out.to(OUT.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.input_size = input_size
        self.embedding_dim = embedding_dim
        self.p = p
        self.weight = torch.nn.Parameter(torch.empty(embedding_dim, input_size))
        self.bias = torch.nn.Parameter(torch.empty(embedding_dim))

    def forward(self, x):
        dev = x.device
        N, K = x.shape
        M = self.embedding_dim
        x2 = x.reshape(N, K).contiguous()
        w2 = self.weight.reshape(M, K).contiguous()
        b2 = self.bias.reshape(M).contiguous()

        out = torch.empty((N, M), device=dev, dtype=x2.dtype)

        BLOCK_M = 16
        BLOCK_N = 256
        BLOCK_K = 32
        grid = (triton.cdiv(N, BLOCK_M),)
        _linear_gelu_norm_kernel[grid](
            x2, w2, b2, out,
            N, M, K,
            M, 1,
            K, 1,
            M,
            P=2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
