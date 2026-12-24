import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_taylor(x):
    # Abramowitz & Stegun 7.1.26 relative error ~1.5e-7
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496337 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = sign * (1.0 - poly * tl.exp(-ax * ax))
    return erf


@triton.jit
def _gelu_exact(x):
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    SQRT2 = 1.4142135623730951
    return 0.5 * x * (1.0 + _erf_taylor(x / SQRT2))


@triton.jit
def _avgpool_gelu_kernel(X, Out,
                         N, C, Lout,
                         C_Lout,
                         BL_C, BL_LO,
                         EVEN_L: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_lo = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_c = pid_c * BL_C + tl.arange(0, BL_C)
    offs_lo = pid_lo * BL_LO + tl.arange(0, BL_LO)

    # out position along L for each pooled element: 2*lo and 2*lo+1
    lo2 = offs_lo * 2

    c_mask = offs_c < C
    lo_mask = offs_lo < Lout
    mask2d = c_mask[:, None] & lo_mask[None, :]

    # base row pointer for x[n, c, :]: stride between channels = L
    # x layout (N, C, L) contiguous
    x_base = X + (pid_n * C + offs_c[:, None]) * Lout * 2 + lo2[None, :]
    # gather two elements
    e0 = tl.load(x_base, mask=mask2d, other=0.0)
    e1 = tl.load(x_base + 1, mask=mask2d, other=0.0)
    avg = (e0 + e1) * 0.5
    y = _gelu_exact(avg)

    # out layout (N, C, Lout)
    out_base = Out + (pid_n * C + offs_c[:, None]) * Lout + offs_lo[None, :]
    tl.store(out_base, y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        Lout = L // 2
        x = x.contiguous()
        out = torch.empty((N, C, Lout), dtype=x.dtype, device=x.device)

        BL_C = 8
        BL_LO = 64

        grid = (triton.cdiv(C, BL_C), triton.cdiv(Lout, BL_LO), N)
        _avgpool_gelu_kernel[grid](x, out, N, C, Lout, C * Lout, BL_C, BL_LO, EVEN_L=(L % 2 == 0))
        return out
