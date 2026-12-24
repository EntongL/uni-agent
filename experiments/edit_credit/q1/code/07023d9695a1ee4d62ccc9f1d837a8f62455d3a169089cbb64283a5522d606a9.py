import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    min_value, lower_triangle,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        # x is [M, K], w is [N, K] (nn.Linear weight)
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    result = tl.maximum(acc, min_value)

    if lower_triangle:
        tri_mask = offs_m[:, None] >= offs_n[None, :]
        result = tl.where(tri_mask, result, 0.0)

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_value, lower_triangle):
        super().__init__()
        self.min_value = min_value
        self.lower_triangle = lower_triangle
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.linear.weight.shape[0]),
                          device=x.device, dtype=torch.float32)
        M = x.shape[0]
        N = self.linear.weight.shape[0]
        K = self.linear.weight.shape[1]
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_clamp_tril_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            self.min_value, self.lower_triangle,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
