import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + n_idx[:, None] * K + k_idx[None, :],
                         mask=(n_idx < N)[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + n_idx, mask=(n_idx < N), other=0.0)
    result = acc + bias[None, :]
    result = tl.math.tanh(result)
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], result,
             mask=m_mask[:, None] & (n_idx < N)[None, :])


@triton.jit
def _sort_row_kernel(
    data_ptr, out_ptr, N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_ptr = data_ptr + pid * N
    idx = tl.arange(0, BLOCK)
    vals = tl.load(row_ptr + idx)

    # Iterative min-extraction sort.
    # For each position i, find the minimum, store it, and mask it out.
    # To mask out exactly one occurrence, we add a tiny epsilon based on
    # the index to break ties, ensuring argmin is unique.
    # Actually, simpler: use a running "removed" count approach.
    # For each i: find min of remaining, store, set that element to inf.
    # To find which element to set to inf, use argmin with axis.

    for i in range(0, BLOCK):
        m = tl.min(vals)
        tl.store(out_ptr + pid * N + i, m)
        # Find index of minimum (first occurrence)
        min_pos = tl.argmin(vals, axis=0)
        vals = tl.where(idx == min_pos, float('inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM, BN, BK = 32, 64, 64
        grid = (M // BM, N // BN)
        _linear_tanh_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )

        sorted_out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        _sort_row_kernel[(M,)](
            out, sorted_out, N,
            BLOCK=N,
            num_warps=4,
        )

        return sorted_out
