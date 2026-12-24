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
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K] (out_features, in_features)
        w = tl.load(w_ptr + (offs_n[:, None] * K) + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, min_value)
    if lower_triangle:
        # output row index = offs_m, col index = offs_n; keep where row >= col
        keep = (offs_m[:, None] >= offs_n[None, :])
        acc = tl.where(keep, acc, 0.0)

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_value, lower_triangle):
        super().__init__()
        self.min_value = min_value
        self.lower_triangle = lower_triangle
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.linear.out_features),
                          dtype=x.dtype, device=x.device)
        M = x.shape[0]
        N = self.linear.out_features
        K = self.linear.in_features
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_clamp_tril_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            self.min_value, self.lower_triangle,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
