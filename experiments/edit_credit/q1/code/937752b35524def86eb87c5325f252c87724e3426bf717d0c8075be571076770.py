import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_expm1_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             M, N, K,
                             BLOCK_M: tl.constexpr,
                             BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Manual GEMM without tl.dot: sum over K of x[m,k] * w[n,k]
    # Process K in chunks of BLOCK_K
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        # x_tile: (BLOCK_M, BLOCK_K)
        x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        # w_tile: (BLOCK_K, BLOCK_N) — w[n,k] at w_ptr + n*K + k
        w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
        w_tile = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)

        # acc[m, n] += sum_k x[m, k] * w[k, n]
        # x_tile is (M, K), w_tile is (K, N)
        # Use tl.dot for the matmul
        acc = tl.dot(x_tile, w_tile, acc)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    y = acc + bias[None, :]

    # SiLU: y * sigmoid(y) = y / (1 + exp(-y))
    silu = y / (1.0 + tl.exp(-y))

    # expm1: exp(silu) - 1
    result = tl.exp(silu) - 1.0

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)
        self.linear.reset_parameters()

    def forward(self, x):
        weight = self.linear.weight  # (N, K)
        bias = self.linear.bias      # (N,)
        M, K = x.shape
        N = weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_silu_expm1_kernel[grid](x, weight, bias, out, M, N, K,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                       BLOCK_K=BLOCK_K)
        return out
