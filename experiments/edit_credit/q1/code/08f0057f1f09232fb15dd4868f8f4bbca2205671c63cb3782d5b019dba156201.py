import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_elu_hardshrink_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    HAS_BIAS: tl.constexpr,
    ELU_ALPHA: tl.constexpr,
    HS_THRESHOLD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Fused: z = x @ W^T + b  ->  elu(z)  ->  hardshrink(z)
    # elu(z)     = z                       if z > 0
    #             alpha * (exp(z) - 1)     if z <= 0
    # hardshrink(z) = z  if |z| > t  else 0
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n)
        acc = acc + bias[None, :].to(tl.float32)

    # elu
    e = tl.where(acc > 0.0, acc, ELU_ALPHA * (tl.exp(acc) - 1.0))
    # hardshrink
    e = tl.where((e < -HS_THRESHOLD) | (e > HS_THRESHOLD), e, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, e.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias

        orig_shape = x.shape
        x2d = x.reshape(-1, x.shape[-1])
        M, K = x2d.shape
        N = weight.shape[0]
        has_bias = bias is not None

        out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_elu_hardshrink_kernel[grid](
            x2d, weight, bias if has_bias else x2d, out,
            M, N, K,
            x2d.stride(0), x2d.stride(1),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            HAS_BIAS=has_bias,
            ELU_ALPHA=1.0,
            HS_THRESHOLD=0.5,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out.reshape(orig_shape[:-1] + (N,))
