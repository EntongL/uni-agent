import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_as(x):
    # Abramowitz & Stegun 7.1.26, max abs err ~1.5e-7 on R. Odd-symmetric.
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    pc = 0.3275911
    sgn = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + pc * ax)
    poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t
    y = 1.0 - poly * tl.exp(-(ax * ax))
    return sgn * y


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr, y_ptr,
    L, LO,
    S: tl.constexpr,
    RSQRT2: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    row_in = tl.program_id(0)

    base = x_ptr + row_in * L
    ybase = y_ptr + row_in * LO

    oo = tl.arange(0, BLOCK_OUT)
    omask = oo < LO

    i0 = oo * S
    i1 = oo * S + 1

    m0 = omask & (i0 < L)
    m1 = omask & (i1 < L)

    v0 = tl.load(base + i0, mask=m0, other=0.0).to(tl.float32)
    v1 = tl.load(base + i1, mask=m1, other=0.0).to(tl.float32)

    cnt = m0.to(tl.float32) + m1.to(tl.float32)
    cnt = tl.where(cnt == 0.0, 1.0, cnt)
    mean = (v0 + v1) / cnt

    # exact GELU (nn.GELU default, erf form): 0.5*m*(1+erf(m*rsqrt2))
    arg = mean * RSQRT2
    e = _erf_as(arg)
    g = 0.5 * mean * (1.0 + e)

    g = tl.where(cnt == 0.0, 0.0, g)
    g = g.to(y_ptr.dtype.element_ty)
    tl.store(ybase + oo, g, mask=omask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.K = 2
        self.S = 2

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        K = self.K
        S = self.S
        LO = (L - K) // S + 1
        dev = x.device
        NC = N * C
        out = torch.empty((N, C, LO), device=dev, dtype=x.dtype)

        BLOCK_OUT = 16
        while BLOCK_OUT < LO:
            BLOCK_OUT *= 2
        if BLOCK_OUT > 4096:
            BLOCK_OUT = 4096

        RSQRT2 = 0.7071067811865476

        grid = (NC,)
        _avgpool1d_gelu_kernel[grid](
            x, out,
            L, LO,
            S=S,
            RSQRT2=RSQRT2,
            BLOCK_OUT=BLOCK_OUT,
        )
        return out
