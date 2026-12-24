import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _triu_polar_kernel(X, Y, Out,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm = offs_m[:, None]
    rn = offs_n[None, :]

    xmask = (rm < M) & (rn < N)
    xptr = X + rm * N + rn
    yptr = Y + rm * N + rn

    xv = tl.load(xptr, mask=xmask, other=0.0)
    yv = tl.load(yptr, mask=xmask, other=0.0)

    # triu with diagonal=1 : keep only where col > row
    upper = rn > rm
    xv = tl.where(upper, xv, 0.0)

    mag = tl.abs(xv)

    cosv = libdevice.cos(yv)
    sinv = libdevice.sin(yv)

    real = mag * cosv
    imag = mag * sinv

    # Out is fp32 buffer of shape (M, N, 2); element (m,n) lives at (m*N+n)*2
    base = (rm * N + rn) * 2
    tl.store(Out + base, real, mask=xmask)
    tl.store(Out + base + 1, imag, mask=xmask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        dev = x.device
        out = torch.empty((M, N, 2), device=dev, dtype=torch.float32)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_polar_kernel[grid](x, y, out, M, N,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        return out.view(M, N).view(torch.complex64)
