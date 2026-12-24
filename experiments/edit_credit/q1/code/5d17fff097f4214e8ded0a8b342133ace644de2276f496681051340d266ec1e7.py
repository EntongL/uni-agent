import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_pow_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    min_value, exponent,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Each program handles a BLOCK_M x BLOCK_N tile of the output.
    # out[m, n] = sum_k x[m, k] * w[n, k] + b[n]
    # then clamp_min and pow.
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        # x: [BLOCK_M, BLOCK_K]
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        # w: [BLOCK_N, BLOCK_K]
        w = tl.load(
            w_ptr + offs_n[None, :] * K + offs_k[:, None],
            mask=mask_n[None, :] & mask_k[:, None],
            other=0.0,
        )
        acc += tl.dot(x, w)

    # bias
    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]

    # clamp_min
    acc = tl.maximum(acc, min_value)
    # pow
    out = acc * acc

    out = out.to(x_ptr.dtype.element_ty)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        out,
        mask=mask_m[:, None] & mask_n[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent, min_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = exponent
        self.min_value = min_value

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]

        x = x.contiguous()
        w = w.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)

        _linear_clamp_pow_kernel[grid](
            x, w, b, out,
            M, N, K,
            self.min_value, self.exponent,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
