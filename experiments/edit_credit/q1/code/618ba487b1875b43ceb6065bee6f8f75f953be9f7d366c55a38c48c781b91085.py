import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_ilv_only_kernel(X, Y, R, S, N2, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # output[m, n] = X[m // R, n // R];  X is (M, N), Y is (N2, M)
    m = tl.program_id(0)
    n = tl.program_id(1)
    offs_m = m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n * BLOCK_N + tl.arange(0, BLOCK_N)
    src_m = offs_m // R
    src_n = offs_n // R
    mask = (src_n < S)[None, :] & (offs_m < N2)[:, None]
    v = tl.load(X + src_m[:, None] * S + src_n[None, :], mask=mask)
    tl.store(Y + offs_m[:, None] * S + offs_n[None, :], v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape
        R = self.repeats
        N2 = N * R
        x = x.contiguous()
        y = torch.empty((N2, M), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 16
        grid = (triton.cdiv(N2, BLOCK_M), triton.cdiv(M, BLOCK_N))
        _rep_ilv_only_kernel[grid](x, y, R, N, N2, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
