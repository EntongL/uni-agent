import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(
    X_ptr,          # (M, K) fp32, row-major
    W_ptr,          # (N, K) fp32, row-major (linear weight)
    B_ptr,          # (N,) fp32 linear bias
    LTB_ptr,        # (N,) fp32 torch.lt bias
    OUT_ptr,        # (M, N) bool, row-major
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(W_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    lin_bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    lt_bias = tl.load(LTB_ptr + offs_n, mask=mask_n, other=0.0)
    y = acc + lin_bias[None, :]
    res = (y < lt_bias[None, :]).to(tl.int8)

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        x = x.contiguous()
        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        lt_bias = self.bias     # (N,)

        out = torch.empty((M, N), device=x.device, dtype=torch.int8)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_lt_kernel[grid](
            x, w, b, lt_bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        return out.view(torch.bool)
