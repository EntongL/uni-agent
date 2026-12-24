import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld


@triton.jit
def _acos_triu_kernel(X, OUT,
                      M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    row_mask = offs_m < M
    col_mask = offs_n < N
    mask2d = row_mask[:, None] & col_mask[None, :]

    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask2d, other=0.0)

    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    y = tld.atan2(tld.sqrt(1.0 - x * x), x)

    # keep upper triangle (row <= col)
    keep = (offs_m[:, None] <= offs_n[None, :]) & mask2d
    y = tl.where(keep, y, 0.0)

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 3:
            B, M, N = shape
            x2d = x.reshape(B * M, N)
            Btot, Mtot, Ntot = B * M, M, N
        else:
            M, N = shape
            x2d = x
            Btot, Mtot, Ntot = M, N, N

        out = torch.empty_like(x2d)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(Mtot, BLOCK_M), triton.cdiv(Ntot, BLOCK_N))
        _acos_triu_kernel[grid](x2d, out, Mtot, Ntot,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        if x.dim() == 3:
            out = out.reshape(shape)
        return out
