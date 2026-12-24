import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_relu_softplus_kernel(
    X,          # *fp32 (M, K) row-major
    W,          # *fp32 (N, K) row-major
    B,          # *fp32 (N,)
    OUT,        # *fp32 (M, N) row-major
    M, K, N,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + offs_k) < K
        a_ptrs = X + (offs_m[:, None] * K) + (k0 + offs_k)[None, :]
        b_ptrs = W + (offs_n[None, :] * K) + (k0 + offs_k)[:, None]
        a = tl.load(a_ptrs, mask=(m_mask[:, None]) & (k_mask[None, :]), other=0.0)
        b = tl.load(b_ptrs, mask=(n_mask[None, :]) & (k_mask[:, None]), other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    # maximum(x, 0)
    acc = tl.maximum(acc, 0.0)
    # softplus(y) = log1p(exp(y)) for y >= 0
    acc = tl.math.log1p(tl.math.exp(acc))

    out_ptrs = OUT + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(m_mask[:, None]) & (n_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.contiguous()
        w = self.linear1.weight
        b = self.linear1.bias
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_relu_softplus_kernel[grid](
            x, w, b, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out


in_features = 128


def get_inputs():
    return [torch.randn(64, in_features)]


def get_init_inputs():
    return [in_features]
