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
        # w is [N, K] (nn.Linear weight), we need w[n, k]
        w_tile = tl.load(w_ptr + n_idx[:, None] * K + k_idx[None, :],
                         mask=(n_idx < N)[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + n_idx, mask=(n_idx < N), other=0.0)
    result = acc + bias[None, :]
    # tanh
    result = tl.math.tanh(result)
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], result,
             mask=m_mask[:, None] & (n_idx < N)[None, :])


@triton.jit
def _sort_rows_kernel(
    data_ptr, out_ptr, M, N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program sorts one row of N elements
    row = data_ptr + pid * N
    # Load the entire row
    vals = tl.load(row + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < N, other=float('inf'))
    # Simple sorting via repeated min extraction (selection sort in vectorized form)
    # For N=512, we do 512 iterations of finding min
    # Better: use a bitonic-like approach or just iterate
    # Since BLOCK=512, we can do a simple approach:
    # Actually, let's use a different strategy - load into a 2D tile and sort
    # For simplicity and correctness, use iterative min extraction
    for i in range(0, N):
        m = tl.min(vals)
        out_ptr + pid * N + i
        tl.store(out_ptr + pid * N + i, m)
        # Set the min position to inf
        vals = tl.where(vals == m, float('inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Match reference: create linear layer for weight/bias init
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        # Compute linear + tanh
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM, BN, BK = 32, 64, 64
        grid = (M // BM, N // BN)
        _linear_tanh_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )

        # Sort each row
        sorted_out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        _sort_rows_kernel[(M,)](
            out, sorted_out, M, N,
            BLOCK=N,
            num_warps=4,
        )

        return sorted_out
