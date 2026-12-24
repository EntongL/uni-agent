import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.)
        w_tile = tl.load(w_ptrs, mask=mask_n[:, None], other=0.)
        acc += tl.dot(x_tile, tl.trans(w_tile))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    if HAS_BIAS:
        b_vals = tl.load(b_ptr + offs_n, mask=mask_n, other=0.)
        acc += b_vals[None, :]

    acc = tl.maximum(acc, 0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        w = self.linear.weight  # (N, K)
        b = self.linear.bias if self.has_bias else None

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        # Ensure minimum dot dimensions
        BLOCK_M = max(BLOCK_M, 16)
        BLOCK_N = max(BLOCK_N, 16)
        BLOCK_K = max(BLOCK_K, 16)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_relu_kernel[grid](
            x, w, b if self.has_bias else x, out,
            M, N, K,
            HAS_BIAS=self.has_bias,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
