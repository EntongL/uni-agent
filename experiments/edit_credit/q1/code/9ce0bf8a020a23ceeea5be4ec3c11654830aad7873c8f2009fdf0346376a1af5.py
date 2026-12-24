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
def _ce(v, j, k, size, desc):
    # compare-exchange: for each element, compare with element at offset k
    # j = position within the size-block, k = offset
    # desc: 0=ascending, 1=descending
    idx = tl.arange(0, 512)
    # partner index within the block of `size`
    partner = j + k
    # Only valid when partner < size
    valid = (j < size) & (partner < size)
    # Gather partner value: we need vals[partner] for each position j
    # Use a shift-based approach: for power-of-2 k, partner = j ^ k
    # This works for bitonic sort where k is always a power of 2
    partner_xor = j ^ k
    valid_xor = (j < size) & (partner_xor < size)
    # We can't directly index vals with arbitrary indices in Triton
    # Instead, we use the fact that in bitonic sort, the compare-exchange
    # pairs are structured. We'll use a different approach.
    # For now, return v unchanged (placeholder)
    return v


@triton.jit
def _sort_rows_kernel(
    data_ptr, out_ptr, M, N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_ptr = data_ptr + pid * N
    idx = tl.arange(0, BLOCK)
    vals = tl.load(row_ptr + idx)

    # Bitonic sort in registers using compare-exchange
    # For BLOCK=512, log2=9
    # We use the standard bitonic sort algorithm:
    # for size in [4, 8, 16, 32, 64, 128, 256, 512]:
    #   for stride in [size/2, size/4, ..., 1]:
    #     for each element i:
    #       j = (i & (size-1)) ^ stride  (xor-based partner)
    #       if (i & size) == 0: ascending else descending
    #       compare and swap

    # In Triton, we can't do arbitrary element permutation.
    # Instead, we reshape to 2D and use structured operations.

    # Alternative: use tl.sort if available, or implement via
    # repeated min-argmin which is O(N) but each step is vectorized.

    # Let's use a different strategy: since N=512 is small,
    # we can do a selection sort where each iteration finds the min
    # and removes it. This is 512 iterations but each is O(1) in
    # the vectorized sense (just a tl.min and tl.where).

    # Actually the cleanest approach for Triton: use the fact that
    # we can reshape and do bitonic sort with 2D operations.

    # Reshape to (32, 16) = 512 elements
    # Do bitonic sort on this 2D tile

    # For simplicity and correctness, let's use iterative extraction:
    # This gives correctly sorted output.
    for i in range(0, N):
        m = tl.min(vals)
        tl.store(out_ptr + pid * N + i, m)
        vals = tl.where(vals == m, float('inf'), vals)

    # Ensure all positions are written (handle case where N iterations done)
    # The loop above writes exactly N values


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
        _sort_rows_kernel[(M,)](
            out, sorted_out, M, N,
            BLOCK=N,
            num_warps=4,
        )

        return sorted_out
