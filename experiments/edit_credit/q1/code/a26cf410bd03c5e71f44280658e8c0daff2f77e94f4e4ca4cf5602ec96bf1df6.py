import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_hardshrink_gelu_kernel(x, weight, bias, out,
                                   M, N, K,
                                   lambda_hs,
                                   BLOCK_M: tl.constexpr,
                                   BLOCK_N: tl.constexpr,
                                   BLOCK_K: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_N
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x.dtype.element_ty)
    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        x_ptrs = x + rows[:, None] * K + k_offsets[None, :]
        w_ptrs = weight + cols[None, :] * K + k_offsets[:, None]
        x_tile = tl.load(x_ptrs)
        w_tile = tl.load(w_ptrs)
        acc += tl.dot(x_tile, w_tile)

    bias_val = tl.load(bias + cols)
    acc += bias_val[None, :]

    # Hardshrink
    abs_acc = tl.abs(acc)
    acc = tl.where(abs_acc > lambda_hs, acc - tl.where(acc > 0, lambda_hs, -lambda_hs), 0.0)

    # GELU (exact erf-based)
    sqrt_half = 0.7071067811865476
    # erf approximation via tanh-based? Reference nn.GELU default approximates="none" -> erf
    gelu = acc * 0.5 * (1 + tl.erf(acc * sqrt_half))

    out_ptrs = out + rows[:, None] * N + cols[None, :]
    tl.store(out_ptrs, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, lambda_hardshrink):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.lambda_hardshrink = lambda_hardshrink
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_hardshrink_gelu_kernel[grid](x, weight, bias, out,
                                             M, N, K,
                                             self.lambda_hardshrink,
                                             BLOCK_M=BLOCK_M,
                                             BLOCK_N=BLOCK_N,
                                             BLOCK_K=BLOCK_K)
        return out
