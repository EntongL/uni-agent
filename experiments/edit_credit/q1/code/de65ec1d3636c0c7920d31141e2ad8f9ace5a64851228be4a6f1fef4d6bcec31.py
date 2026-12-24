import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _local_argmax_kernel(X_ptr, PARTIAL_VAL_ptr, PARTIAL_IDX_ptr,
                         M, K,
                         BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # Each program handles a BLOCK_M x BLOCK_K tile of the (M, K) squeezed matrix
    # Computes local max value and corresponding flat index
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_2d = mask_m[:, None] & mask_k[None, :]

    # Load from original (1, 1, M, K) tensor - contiguous, so offset = m*K + k
    vals = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :],
                   mask=mask_2d, other=float('-inf'))

    # Find local max
    local_max_val = tl.max(vals)

    # Find first position (row-major) achieving local max
    # Flat index within full matrix: m * K + k
    flat_idxs = offs_m[:, None] * K + offs_k[None, :]
    # We want the minimum flat index where vals == local_max_val
    sentinel = M * K + 1
    candidates = tl.where((vals == local_max_val) & mask_2d, flat_idxs, tl.full((BLOCK_M, BLOCK_K), sentinel, dtype=flat_idxs.dtype))
    local_argmin_idx = tl.min(candidates)

    # Store partial results
    partial_pid = pid_m * tl.num_programs(1) + pid_k
    tl.store(PARTIAL_VAL_ptr + partial_pid, local_max_val)
    tl.store(PARTIAL_IDX_ptr + partial_pid, local_argmin_idx)


@triton.jit
def _global_reduce_kernel(PARTIAL_VAL_ptr, PARTIAL_IDX_ptr, OUT_ptr,
                          num_partials,
                          BLOCK_SIZE: tl.constexpr):
    # Reduce partial results to global argmax
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_partials

    pvals = tl.load(PARTIAL_VAL_ptr + offs, mask=mask, other=float('-inf'))
    pidxs = tl.load(PARTIAL_IDX_ptr + offs, mask=mask, other=999999999)

    # Global max value
    gmax = tl.max(pvals)

    # Among all partials achieving gmax, pick the one with smallest flat index
    # (this gives us the first occurrence in row-major order)
    is_gmax = (pvals == gmax) & mask
    # For those achieving gmax, we want min index; for others, sentinel
    sent_idx = 999999999
    effective_idx = tl.where(is_gmax, pidxs, sent_idx)
    global_argmax = tl.min(effective_idx)

    tl.store(OUT_ptr, global_argmax.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        # x: (1, 1, M, K) contiguous, squeeze_dims=1
        # After squeeze: (1, M, K), argmax over M*K elements
        # Squeezed 2D matrix is (M, K) since first dim is also 1
        dims = list(x.shape)
        # Remove squeezed dim
        squeezed_dims = [d for i, d in enumerate(dims) if i != self.squeeze_dims]
        # squeezed_dims = [1, M, K] for our case
        # The effective 2D matrix for argmax: flatten all but consider as (rows, cols)
        # For shape (1, M, K): treat as M rows, K cols
        # General: product of all dims except last = rows, last dim = cols
        K = squeezed_dims[-1]
        M = 1
        for d in squeezed_dims[:-1]:
            M *= d

        total_elems = M * K
        num_m_blocks = triton.cdiv(M, 16)
        num_k_blocks = triton.cdiv(K, 16)
        num_partials = num_m_blocks * num_k_blocks

        device = x.device
        partial_vals = torch.empty(num_partials, dtype=x.dtype, device=device)
        partial_idxs = torch.empty(num_partials, dtype=torch.int32, device=device)
        out = torch.empty((), dtype=torch.int64, device=device)

        BLOCK_M = 16
        BLOCK_K = 16

        _local_argmax_kernel[(num_m_blocks, num_k_blocks)](
            x, partial_vals, partial_idxs, M, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K
        )

        BLOCK_REDUCE = triton.next_power_of_2(num_partials)
        if BLOCK_REDUCE < 16:
            BLOCK_REDUCE = 16
        _global_reduce_kernel[(1,)](
            partial_vals, partial_idxs, out, num_partials,
            BLOCK_SIZE=BLOCK_REDUCE
        )

        return out
