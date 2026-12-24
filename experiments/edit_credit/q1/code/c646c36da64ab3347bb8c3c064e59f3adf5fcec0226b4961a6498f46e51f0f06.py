import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_isin_kernel(
    X_ptr, VALUES_ptr, OUT_ptr,
    M, N, VALUES_N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BV: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x / (1.0 + tl.exp(-x))  # (BLOCK_M, BLOCK_N)

    # We need to check for each element if it's in values.
    # Values is 1D of size VALUES_N (padded to BV which is power of 2).
    # Strategy: loop over values in steps, OR-ing the equality results.
    # Since BV is constexpr, we can do a static loop.
    # But Triton doesn't support Python-level loops over constexpr easily in all versions.
    # Alternative: use a 2D comparison by reshaping.
    #
    # Let's try: compare silu_x (BM, BN) with each value scalar in a unrolled way.
    # Actually, let's use the fact that we can do:
    # acc = zeros(BM, BN, dtype=int1)
    # for v_idx in range(BV):  # this won't work in triton.jit
    #
    # Better approach: since BV is small (32), load values and do broadcast in 2D.
    # We can't easily do 3D, so let's flatten: treat (BM*BN) elements and compare with BV values.
    #
    # Alternative simple approach for small tensors:
    # Use tl.where with a reduction. Let's try summing matches.

    # Load all values into a vector
    offs_v = tl.arange(0, BV)
    v_mask = offs_v < VALUES_N
    vals = tl.load(VALUES_ptr + offs_v, mask=v_mask, other=float('inf'))  # (BV,)

    # For each (m, n) position, we need OR over v of (silu_x[m,n] == vals[v])
    # Let's do this by iterating through value chunks using a while loop in Triton
    # Actually, let's try a different decomposition:
    # Reshape silu_x to (BM*BN, 1) and vals to (1, BV), compare, then reduce.
    # But 3D might not work. Let's try 2D: (BM*BN, BV)

    # Flatten silu_x to 1D: (BM*BN,)
    silu_flat = tl.reshape(silu_x, (BLOCK_M * BLOCK_N,))  # (BM*BN,)

    # Now we want (BM*BN, BV) comparison
    # silu_flat[:, None] == vals[None, :]  -> (BM*BN, BV)
    cmp_2d = (silu_flat[:, None] == vals[None, :])  # (BM*BN, BV) bool
    # Sum along axis=1: (BM*BN,)
    match_count = tl.sum(cmp_2d.to(tl.int32), axis=1)  # (BM*BN,)
    result_flat = match_count > 0  # (BM*BN,) bool

    # Reshape back to (BM, BN)
    result = tl.reshape(result_flat, (BLOCK_M, BLOCK_N))

    # Store
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        VALUES_N = values.shape[0]

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        BV = triton.next_power_of_2(VALUES_N)

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_isin_kernel[grid](
            x, values, out,
            M, N, VALUES_N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BV=BV,
        )
        return out
