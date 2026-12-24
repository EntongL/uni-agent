import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_isin_kernel(X_ptr, VALUES_ptr, OUT_ptr,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_tile = tl.load(x_ptrs)
    silu_x = x_tile * tl.sigmoid(x_tile)

    vals = tl.load(VALUES_ptr + offs_k)

    match = (silu_x[:, :, None] == vals[None, None, :]).to(tl.int32)
    isin_sum = tl.sum(match, axis=2)
    isin_result = (isin_sum > 0)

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
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)
        _silu_isin_kernel[(1,)](x, values, out, M, N, K,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
