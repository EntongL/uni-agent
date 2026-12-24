import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_act_kernel(
    x_ptr,          # (M, K) contiguous
    w_ptr,          # (N, K) contiguous
    b_ptr,          # (N,)
    out_ptr,        # (M, N) contiguous
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_LOOP: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # Fused Linear (x @ w^T + b) + ELU + hardshrink, K-reduction via tl.sum.
    # No tl.dot (masked 2D dot operands are rejected on this backend).
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for kk in range(0, K_LOOP):
        offs_k = kk * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        # x tile: (BM, BK)
        xt = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                     mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w tile: (BN, BK)
        wt = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                     mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        # out[m,n] = sum_k x[m,k] * w[n,k]
        acc += tl.sum(xt[:, None, :] * wt[None, :, :], axis=2)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    # ELU
    elu = tl.where(acc < 0, (1.0 - tl.exp(acc)), acc)
    # hardshrink: lambda = 0.5
    hs = tl.where((elu > 0.5) | (elu < -0.5), elu, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, hs, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _fused_act_elementwise_kernel(
    x_ptr,          # (M, N) precomputed linear output
    out_ptr,        # (M, N)
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    elu = tl.where(x < 0, (1.0 - tl.exp(x)), x)
    hs = tl.where((elu > 0.5) | (elu < -0.5), elu, 0.0)
    tl.store(out_ptr + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1.0 / (in_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        x2 = x.reshape(M, K).contiguous()
        w = self.weight.contiguous()
        b = self.bias.contiguous()

        out = torch.empty((M, N), dtype=x2.dtype, device=x2.device)

        if K <= 2048:
            BLOCK_M = 16
            BLOCK_N = 16
            BLOCK_K = 128
            K_LOOP = triton.cdiv(K, BLOCK_K)
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _fused_linear_act_kernel[grid](
                x2, w, b, out, M, N, K,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, K_LOOP=K_LOOP,
            )
        else:
            # fallback: linear via torch, then fused elementwise act in triton
            pre = torch.nn.functional.linear(x2, w, b)
            total = M * N
            BLOCK_SIZE = 256
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _fused_act_elementwise_kernel[grid](pre, out, total, BLOCK_SIZE=BLOCK_SIZE)

        return out.contiguous()
