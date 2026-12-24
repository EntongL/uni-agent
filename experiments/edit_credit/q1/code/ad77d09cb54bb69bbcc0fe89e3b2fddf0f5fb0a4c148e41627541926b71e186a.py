import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_linear_kernel(
    X,          # *f32 [M, K]
    W,          # *f32 [N, K]  (nn.Linear weight)
    WBias,      # *f32 [N]     (nn.Linear bias)
    ExtraBias,  # *f32 [N]     (self.bias)
    Out,        # *f32 [M, N]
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

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a_mask = mask_m[:, None] & (offs_k[None, :] < K)
        b_mask = mask_n[:, None] & (offs_k[None, :] < K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        a = (a > 0) | (a < 1)
        a = a.to(tl.float32)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    w_bias = tl.load(WBias + offs_n, mask=mask_n, other=0.0)
    e_bias = tl.load(ExtraBias + offs_n, mask=mask_n, other=0.0)
    acc = acc + w_bias[None, :] + e_bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _logical_or_linear_kernel[grid](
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
