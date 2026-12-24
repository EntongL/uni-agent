import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_kernel(X, Y, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    val = tl.load(x_ptrs, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)

    out_offs = 2 * offs_m
    y_ptrs_even = Y + out_offs[:, None] * N + offs_n[None, :]
    y_ptrs_odd = Y + (out_offs[:, None] + 1) * N + offs_n[None, :]
    tl.store(y_ptrs_even, val, mask=mask)
    tl.store(y_ptrs_odd, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        y = torch.empty((2 * M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_repeat_kernel[grid](x, y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
