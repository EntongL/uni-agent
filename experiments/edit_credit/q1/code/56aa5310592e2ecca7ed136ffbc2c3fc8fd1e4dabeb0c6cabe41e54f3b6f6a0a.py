import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isin_kernel(X_PTR, VALUES_PTR, OUT_PTR,
                      M, N, NV,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_NV: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_ptrs = X_PTR + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x / (1.0 + tl.exp(-x))

    # isin: for each element, check if it matches any value in values
    # Load values and compare
    found = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)
    for v_start in range(0, NV, BLOCK_NV):
        offs_v = v_start + tl.arange(0, BLOCK_NV)
        v_mask = offs_v < NV
        vals = tl.load(VALUES_PTR + offs_v, mask=v_mask, other=0.0)
        # Compare each silu_x element with each value
        # silu_x: (BLOCK_M, BLOCK_N, 1), vals: (1, 1, BLOCK_NV)
        match = (silu_x[:, :, None] == vals[None, None, :])
        # Reduce over value dimension
        match_any = tl.max(match.to(tl.int8), axis=2).to(tl.int1)
        found = found | match_any

    out_ptrs = OUT_PTR + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, found, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))
        self.input_shape = input_shape
        self.values_shape = values_shape

    def forward(self, x, values):
        M, N = x.shape
        NV = values.shape[0]
        x_contig = x.contiguous()
        values_contig = values.contiguous()
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_NV = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_isin_kernel[grid](
            x_contig, values_contig, out,
            M, N, NV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_NV=BLOCK_NV,
        )
        return out
