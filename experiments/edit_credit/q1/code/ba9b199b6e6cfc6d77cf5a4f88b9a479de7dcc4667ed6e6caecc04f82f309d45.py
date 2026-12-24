import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(
    x_ptr,          # [M, K]
    w_ptr,          # [N, K]  (nn.Linear weight, out x in)
    b_ptr,          # [N]
    out_ptr,        # [M, N]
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

    m_mask = offs_m < M
    n_mask = offs_n < N

    # y = x @ W^T + b   (same shared weight/bias as the reference nn.Linear)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_mask = (offs_k + k) < K
        x_ptrs = x_ptr + offs_m[:, None] * K + (offs_k + k)[None, :]
        w_ptrs = w_ptr + offs_n[None, :] * K + (offs_k + k)[:, None]
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(x, w)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

    # silu(z) = z * sigmoid(z)
    z = acc
    s = tl.sigmoid(z)
    h = z * s

    # expm1(h) = exp(h) - 1
    e = tl.exp(h)
    out = e - 1.0

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)  # shared weight/bias

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M = x.shape[0]
        N = self.in_features
        K = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_linear_expm1_kernel[grid](
            x, w, b, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
