import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_linear_kernel(
    X_ptr,          # [M, N] fp32 input
    W_ptr,          # [N, N] fp32 linear weight
    B_ptr,          # [N]   fp32 linear bias
    OUT_ptr,        # [M, N] fp32 output
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # acc[m, n] = sum_k act(x[m,k]) * W[n,k]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, N, BLOCK_K):
        # X[m, k]
        x_ptrs = X_ptr + offs_m[:, None] * N + offs_k[None, :]
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < N), other=0.0)
        # act = hardswish(tanh(x)): hardswish(z) = z * clamp(z+3,0,6) / 6
        t = tl.exp(x * 2.0)
        t = (t - 1.0) / (t + 1.0)              # tanh(x)
        c = t + 3.0
        c = tl.maximum(c, 0.0)
        c = tl.minimum(c, 6.0)
        act = t * c / 6.0
        # W[n, k] -> transposed [k, n]
        w_ptrs = W_ptr + offs_n[None, :] * N + offs_k[:, None]
        w = tl.load(w_ptrs, mask=(offs_k[:, None] < N) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(act, w)

    # bias[n]
    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(N)
        grid = (M // BM, N // BN)
        _tanh_hardswish_linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
