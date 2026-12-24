import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isin_kernel(X_ptr, VALUES_ptr, OUT_ptr,
                      M, N, KV,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KV: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load x tile: (BLOCK_M, BLOCK_N)
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # Compute SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x / (1.0 + tl.exp(-x))

    # Load values and check isin
    # For each element in silu_x, check if it matches any value in VALUES
    # VALUES has KV elements
    # We'll loop over KV in blocks of BLOCK_KV
    isin_result = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)

    for kv_start in range(0, KV, BLOCK_KV):
        offs_kv = kv_start + tl.arange(0, BLOCK_KV)
        mask_kv = offs_kv < KV
        vals = tl.load(VALUES_ptr + offs_kv, mask=mask_kv, other=0.0)  # (BLOCK_KV,)
        # Compare: silu_x[:, :, None] == vals[None, None, :]
        # Shape: (BLOCK_M, BLOCK_N, BLOCK_KV)
        match = (silu_x[:, :, None] == vals[None, None, :])  # (BLOCK_M, BLOCK_N, BLOCK_KV)
        # Reduce over KV dimension: any match
        match_any = tl.max(match.to(tl.int8), axis=2).to(tl.int1)  # (BLOCK_M, BLOCK_N)
        isin_result = isin_result | match_any

    # Store result as bool (int8)
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, isin_result.to(tl.int8), mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        KV = values.shape[0]

        x_contig = x.contiguous()
        values_contig = values.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_KV = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _silu_isin_kernel[grid](
            x_contig, values_contig, out,
            M, N, KV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_KV=BLOCK_KV,
        )

        return out
