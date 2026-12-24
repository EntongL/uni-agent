import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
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

    mask_m = offs_m < M
    mask_n = offs_n < N

    # x is (M, K) row-major, w is (N, K) row-major.
    # Linear computes out[m, n] = sum_k x[m, k] * w[n, k] + lin_bias[n]
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        # explicit outer product reduction over K: acc[m, n] += sum_k a[m, k] * b[n, k]
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    lin_bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += lin_bias[None, :]

    second_bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
    result = acc < second_bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_m[:, None] & mask_n[None, :])


def _next_pow2(x):
    x = int(x)
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.linear.out_features

        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BLOCK_M = _next_pow2(M)
        BLOCK_M = max(16, min(BLOCK_M, 128))
        BLOCK_N = 32
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_lt_kernel[grid](
            x,
            self.linear.weight,
            self.linear.bias,
            self.bias,
            out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
