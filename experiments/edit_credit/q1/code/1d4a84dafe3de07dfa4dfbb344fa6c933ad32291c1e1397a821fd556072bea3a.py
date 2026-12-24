import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_hardtanh_hardsigmoid_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_blocks = N // BLOCK_N
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_idx = m_start + tl.arange(0, BLOCK_M)
    n_idx = n_start + tl.arange(0, BLOCK_N)
    m_mask = m_idx < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        k_idx = k + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :], mask=m_mask[:, None], other=0)
        b = tl.load(w_ptr + n_idx[None, :] * K + k_idx[:, None])
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + n_idx)
    result = acc + bias[None, :]
    # hardtanh: clamp to [-1, 1]
    result = tl.minimum(tl.maximum(result, -1.0), 1.0)
    # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
    result = tl.minimum(tl.maximum(result / 6.0 + 0.5, 0.0), 1.0)

    out_idx = m_idx[:, None] * N + n_idx[None, :]
    tl.store(out_ptr + out_idx, result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], self.out_features, device=x.device, dtype=x.dtype)
        M, K = x.shape
        N = self.out_features
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32
        grid = ((M // BLOCK_M) * (N // BLOCK_N),)
        _linear_hardtanh_hardsigmoid_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
