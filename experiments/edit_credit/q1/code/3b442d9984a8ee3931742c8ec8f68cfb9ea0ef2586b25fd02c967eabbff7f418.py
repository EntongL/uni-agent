import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    count_dim,  # which dim of (B, M, N) to count_nonzero over
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one (batch, m_tile) block of output.
    # We compute the full C[b, m_tile, :] for a tile, then count nonzero along count_dim.
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # Load x tile: (BLOCK_M, BLOCK_K)
    # x[b, m, k] -> x_ptr + b*M*K + m*K + k
    k = tl.arange(0, BLOCK_K)
    mask_k = k < K

    # We'll accumulate over K in chunks. Since K may be small, just do a full K loop.
    # Actually for simplicity, let's just do the matmul with a K-loop.
    # x_ptr: shape (B, M, K), stride: M*K, K, 1
    # y_ptr: shape (B, K, N), stride: K*N, N, 1
    # out: depends on count_dim

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + b * M * K + offs_m[:, None] * K + k_offs[None, :],
                         mask=(mask_m[:, None] & (k_offs[None, :] < K)), other=0.0)
        y_tile = tl.load(y_ptr + b * K * N + k_offs[:, None] * N + offs_n[None, :],
                         mask=((k_offs[:, None] < K) & mask_n[None, :]), other=0.0)
        acc += tl.dot(x_tile, y_tile)

    # Now acc is C[b, m_start:m_start+BLOCK_M, 0:N] (BLOCK_M, BLOCK_N)
    # Count nonzero along count_dim of (B, M, N)
    # count_dim=0: count over B -> out shape (M, N)
    # count_dim=1: count over M -> out shape (B, N)
    # count_dim=2: count over N -> out shape (B, M)

    # For this kernel, each program handles one (b, m_tile).
    # If count_dim == 2 (count over N): we can sum within this tile along N.
    #   out[b, m] = sum over n of (C[b,m,n] != 0)
    #   This is (BLOCK_M,) result per program.
    # If count_dim == 1 (count over M): we need to sum over all m for a given b, n.
    #   That requires cross-program reduction over m. Hard in single kernel.
    # If count_dim == 0 (count over B): sum over all b for a given m, n.
    #   Also cross-program.

    # Given the reference uses dim=2 (N), let's handle the general case.
    # For dim=2: straightforward within-tile reduction.
    # For dim=0 or 1: we'd need atomics or a different approach.

    # Let's handle dim=2 (most common for count_nonzero on matmul output) directly,
    # and for dim=0/1 use atomics.

    nonzero = (acc != 0).to(tl.int32)

    if count_dim == 2:
        # Count along N (axis 1 of acc which is (BLOCK_M, BLOCK_N))
        counts = tl.sum(nonzero, axis=1)  # (BLOCK_M,)
        # out[b, m]
        out_ptrs = out_ptr + b * M + offs_m
        tl.store(out_ptrs, counts, mask=mask_m)
    elif count_dim == 1:
        # Count along M (axis 0 of acc which is (BLOCK_M, BLOCK_N))
        # For this tile, partial counts per n: (BLOCK_N,)
        partial = tl.sum(nonzero, axis=0)  # (BLOCK_N,)
        # out[b, n] - need atomic add since multiple m_tiles contribute
        out_ptrs = out_ptr + b * N + offs_n
        tl.atomic_add(out_ptrs, partial, mask=mask_n)
    else:
        # count_dim == 0: count along B
        # partial per (m, n): (BLOCK_M, BLOCK_N)
        # out[m, n] - atomic add
        out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
        tl.atomic_add(out_ptrs, nonzero, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        count_dim = self.dim

        # Choose block sizes
        BLOCK_M = min(M, 16)
        BLOCK_N = min(N, 16)
        BLOCK_K = min(K, 16)
        # Make them powers of 2 for tl.dot compatibility
        BLOCK_M = max(1, triton.next_power_of_2(min(M, 16)))
        BLOCK_N = max(1, triton.next_power_of_2(min(N, 16)))
        BLOCK_K = max(1, triton.next_power_of_2(min(K, 16)))

        if count_dim == 2:
            # out shape: (B, M)
            out = torch.empty((B, M), device=x.device, dtype=torch.int64)
        elif count_dim == 1:
            # out shape: (B, N)
            out = torch.zeros((B, N), device=x.device, dtype=torch.int64)
        else:
            # out shape: (M, N)
            out = torch.zeros((M, N), device=x.device, dtype=torch.int64)

        grid = (triton.cdiv(M, BLOCK_M), B)
        _bmm_count_nonzero_kernel[grid](
            x, y, out,
            B, M, K, N,
            count_dim,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
