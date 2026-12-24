import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_kernel(X, OUT, xnumel, clip_min, clip_max, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < xnumel
    x = tl.load(X + offsets, mask=mask)
    silu_x = x / (1.0 + tl.exp(-x))
    silu_x = tl.maximum(silu_x, clip_min)
    silu_x = tl.minimum(silu_x, clip_max)
    tl.store(OUT + offsets, silu_x, mask=mask)


@triton.jit
def _gemm_kernel(A, B, C, BIAS,
                 M, N, K,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)

    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a_ptrs = A + rm[:, None] * K + rk[None, :]
        b_ptrs = B + rn[None, :] * K + rk[:, None]
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)

    bias_val = tl.load(BIAS + rn)
    acc += bias_val[None, :]

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.linear = nn.Linear(input_features, output_features)

    def forward(self, x):
        x_shape = x.shape
        x_numel = x.numel()
        M, K = x_shape
        N = self.linear.weight.shape[0]

        x_flat = x.reshape(-1)
        silu_clipped_flat = torch.empty_like(x_flat)

        BLOCK_SIZE_EW = 1024
        grid_ew = (triton.cdiv(x_numel, BLOCK_SIZE_EW),)
        _silu_clip_kernel[grid_ew](x_flat, silu_clipped_flat, x_numel,
                                   self.clip_min, self.clip_max,
                                   BLOCK_SIZE=BLOCK_SIZE_EW)

        silu_clipped = silu_clipped_flat.reshape(x_shape)

        output = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(64, triton.next_power_of_2(M))
        BLOCK_N = min(64, triton.next_power_of_2(N))
        BLOCK_K = 32

        grid_gemm = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_kernel[grid_gemm](silu_clipped, self.linear.weight, output, self.linear.bias,
                                M, N, K,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return output
