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
    lower = offs_m[:, None] > offs_n[None, :]
    upper = col_mask[None, :] & row_mask[:, None]

    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    # masked load: masked-off lanes return other=0.0 (no raw address read).
    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # elementwise acos(v) in [0, pi] via atan2(sin, cos); matches torch.acos.
    xx = tl.minimum(tl.maximum(x, -1.0), 1.0)
    sinp = tld.sqrt(1.0 - xx * xx)
    y = tld.atan2(sinp, xx)

    # upper triangle keeps acos(x); strictly-lower triangle zeroed.
    y = tl.where(~lower, y, 0.0)

    # write only the upper triangle (upper is a literal of the block extent).
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], y, mask=mask2d & upper)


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
