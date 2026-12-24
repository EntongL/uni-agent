import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isin_kernel(X_ptr, VALUES_ptr, OUT_ptr,
                      M, N, NV,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_NV: tl.constexpr):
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

    # Apply SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x / (1.0 + tl.exp(-x))

    # Load values: (BLOCK_NV,)
    offs_nv = tl.arange(0, BLOCK_NV)
    mask_nv = offs_nv < NV
    values = tl.load(VALUES_ptr + offs_nv, mask=mask_nv, other=0.0)

    # Check isin: for each element in silu_x, check if it equals any value
    # silu_x: (BLOCK_M, BLOCK_N, 1), values: (1, 1, BLOCK_NV)
    silu_x_exp = silu_x[:, :, None]
    values_exp = values[None, None, :]
    mask_nv_exp = mask_nv[None, None, :]

    # Equality check
    eq = (silu_x_exp == values_exp) & mask_nv_exp  # (BLOCK_M, BLOCK_N, BLOCK_NV)

    # Any match along NV dimension
    isin_result = tl.max(tl.where(eq, 1, 0), axis=2)  # (BLOCK_M, BLOCK_N)

    # Store result as int8 (bool)
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, isin_result.to(tl.int8), mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        NV = values.shape[0]

        x_contig = x.contiguous()
        values_contig = values.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=torch.int8)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_NV = max(triton.next_power_of_2(NV), 2)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _silu_isin_kernel[grid](
            x_contig, values_contig, out,
            M, N, NV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_NV=BLOCK_NV,
        )

        return out.bool()
