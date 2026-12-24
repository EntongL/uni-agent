import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_clamp_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    tl.store(OUT + offs, x, mask=mask)


@triton.jit
def _linear_gemm_kernel(A, B, Bias, C,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)

        acc += tl.dot(a, b)

    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    c_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight
        bias = self.linear.bias

        M, K = x.shape
        N = weight.shape[0]
        dtype = x.dtype

        clamped = torch.empty_like(x)
        numel = x.numel()
        BLOCK_C = 1024
        _hardtanh_clamp_kernel[(triton.cdiv(numel, BLOCK_C),)](
            x, clamped, numel, BLOCK_SIZE=BLOCK_C)

        out = torch.empty((M, N), device=x.device, dtype=dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_gemm_kernel[grid](
            clamped, weight, bias, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return out
