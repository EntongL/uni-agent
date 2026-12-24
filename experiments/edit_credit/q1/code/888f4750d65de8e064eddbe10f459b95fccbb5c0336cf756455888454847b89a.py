import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isin_kernel(X_ptr, VALUES_ptr, OUT_ptr,
                      M, N, NV,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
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

    # Loop over values one at a time to avoid large 3D tile
    isin_result = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for vv in range(0, NV):
        val = tl.load(VALUES_ptr + vv)
        eq = (silu_x == val) & mask_2d
        isin_result = isin_result | eq.to(tl.int32)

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

        BLOCK_M = 4
        BLOCK_N = 8

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _silu_isin_kernel[grid](
            x_contig, values_contig, out,
            M, N, NV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        return out.bool()
