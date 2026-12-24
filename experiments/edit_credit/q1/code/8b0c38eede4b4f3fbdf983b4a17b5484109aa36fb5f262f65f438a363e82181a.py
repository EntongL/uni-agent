import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_isin_kernel(X_ptr, VALUES_ptr, OUT_ptr,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_tile = tl.load(x_ptrs)
    silu_x = x_tile * tl.sigmoid(x_tile)

    # Loop over K values, accumulating OR
    result = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in tl.range(0, K):
        v = tl.load(VALUES_ptr + k)
        match = (silu_x == v).to(tl.int32)
        result = result | match

    isin_result = (result > 0)
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, isin_result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        K = values.shape[0]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 4
        grid = (triton.cdiv(M, BLOCK_M),)
        _silu_isin_kernel[grid](x, values, out, M, N, K,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
