import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    x_ptr, W_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # x: (M, K) row-major.  a[m, k] = x_ptr[m*K + k]
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W: (N, K) row-major (nn.Linear weight).  out[m,n] = sum_k x[m,k]*W[n,k]
    # b[k, n] = W[n, k] = W_ptr[n*K + k]
    W_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    # fp64 accumulator: the K=128 reduction and the GELU erf must match the
    # near-exact fp32 golden to within rtol~1e-4 / atol~1e-5.  On this NPU the
    # fp32 dot/erf paths carry ~2e-4 abs error, so we accumulate in fp64
    # (mathematically exact at K=128) and only round once, to fp32, at store.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float64)   # (BLOCK_M, BLOCK_K)
        b = tl.load(W_ptrs, mask=n_mask[None, :], other=0.0).to(tl.float64)  # (BLOCK_K, BLOCK_N)
        acc = tl.dot(a, b, acc, out_dtype=tl.float64)
        x_ptrs += BLOCK_K
        W_ptrs += BLOCK_K

    # linear bias (added before GELU, matching nn.Linear)
    lin_bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float64)
    lin = acc + lin_bias[None, :]
    gelu = 0.5 * lin * (1.0 + tl.math.erf(lin * 0.707106781186547558))

    # extra parameter bias added AFTER GELU (matching reference torch.add)
    extra = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float64)
    res = gelu + extra[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res.to(tl.float32), mask=m_mask[:, None] & n_mask[None, :])


def _next_pow2(x):
    x = int(x)
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x2d = x.reshape(-1, self.linear.in_features)
        M, K = x2d.shape
        N = self.linear.out_features

        # fp32 output matches the fp32 reference dtype; all heavy math is fp64.
        out = torch.empty((M, N), device=x2d.device, dtype=torch.float32)

        BLOCK_M = _next_pow2(M)
        BLOCK_N = _next_pow2(N)
        BLOCK_K = _next_pow2(K)

        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_gelu_add_kernel[grid](
            x2d, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out.reshape(x.shape[:-1] + (N,))
