import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    min_value, lower_triangle,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K] (out_features, in_features); we want w[offs_n, offs_k]
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    acc = tl.maximum(acc, min_value)

    if lower_triangle:
        # keep only lower triangle: row index >= col index
        tri_mask = offs_m[:, None] >= offs_n[None, :]
        acc = tl.where(tri_mask, acc, 0.0)

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=out_mask)


def _run_kernel(x, w, b, min_value, lower_triangle):
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BM, BN, BK = 32, 32, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_clamp_tril_kernel[grid](
        x, w, b, out, M, N, K, min_value, lower_triangle,
        BM=BM, BN=BN, BK=BK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_value, lower_triangle):
        super().__init__()
        self.min_value = min_value
        self.lower_triangle = lower_triangle
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        return _run_kernel(x, w, b, self.min_value, self.lower_triangle)
