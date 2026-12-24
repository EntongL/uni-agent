import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                 M, N, K,
                 BLOCK_M: tl.constexpr,
                 BLOCK_N: tl.constexpr,
                 K_BLOCK: tl.constexpr):
    """Debug: just compute linear(x) = x @ W.T + b, no activation."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    offs_k = tl.arange(0, K_BLOCK)
    k_mask = offs_k < K

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)

    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    w_tile = tl.load(w_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0.0)

    x_3d = x_tile[:, None, :]
    w_3d = w_tile[None, :, :]
    prod = x_3d * w_3d
    acc = tl.sum(prod, axis=2)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    y = acc + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)
        self.linear.reset_parameters()

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        K_BLOCK = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_kernel[grid](x, weight, bias, out, M, N, K,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                           K_BLOCK=K_BLOCK)
        return out
