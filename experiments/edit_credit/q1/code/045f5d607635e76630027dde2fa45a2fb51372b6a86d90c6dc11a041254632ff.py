import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.libdevice import acos as _ld_acos


@triton.jit
def _acos_triu_kernel(X, OUT, B, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    base = pid_b * M * N
    x_ptrs = X + base + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs)

    a = _ld_acos(x)

    # triu on the last two dims: keep where col >= row (n >= m)
    mask = (offs_n[None, :] >= offs_m[:, None])
    a = tl.where(mask, a, 0.0)

    out_ptrs = OUT + base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, a)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        if x.dim() == 2:
            B, M, N = 1, x.shape[0], x.shape[1]
        else:
            B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _acos_triu_kernel[grid](x, out, B, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


Model = ModelNew
