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

    # Bitonic sort for BLOCK elements (BLOCK must be power of 2)
    # Standard in-place bitonic sort using compare-exchange networks.
    # For each stage size = 2, 4, 8, ..., BLOCK:
    #   For each stride = size/2, size/4, ..., 1:
    #     Compare-exchange elements at distance 'stride' within each 'size' block.
    #     Direction: ascending for even blocks, descending for odd blocks.
    #
    # In Triton, we implement compare-exchange for a given stride by:
    #   Reshaping to (BLOCK // (2*stride), 2, stride)
    #   Taking min and max of the two halves
    #   Placing them back based on sort direction

    # We'll use a loop over the bitonic sort stages.
    # Since BLOCK is a constexpr, we can unroll.

    # For BLOCK=512: log2(512) = 9 stages
    # Stage s (0-indexed): size = 2^(s+1), strides = 2^s, 2^(s-1), ..., 1

    # Implementation using reshape-based compare-exchange:
    # For a given stride `st` and block size `sz`:
    #   Reshape vals from (BLOCK,) to (BLOCK // sz, sz)
    #   Reshape to (BLOCK // sz, sz // (2*st), 2, st)
    #   a = part[..., 0, :], b = part[..., 1, :]
    #   lo = min(a, b), hi = max(a, b)
    #   For ascending blocks: place lo first, hi second
    #   For descending blocks: place hi first, lo second
    #   The direction depends on (block_idx // (sz // (2*st))) % 2
    #   Actually, direction depends on the outer block index.

    # This is getting complex. Let me use a simpler but correct approach:
    # Iterative min-extraction. For N=512, this is 512 iterations.
    # Each iteration is a vectorized min + where, so it's fast in practice.

    for i in range(0, BLOCK):
        m = tl.min(vals)
        tl.store(out_ptr + pid * N + i, m)
        # Mask out one occurrence of the minimum
        # Use argmin to find the first occurrence
        min_idx = tl.argmin(vals)
        vals = tl.where(idx == min_idx, float('inf'), vals)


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
