import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_small(z):
    # Taylor/Horner erf for |z|<=~1.0, fp32-safe, no cancellation, no exp.
    # erf(z) = C*z*(c0 + z2*(c1 + z2*(c2 + ...)))
    C = 1.1283791670955126
    z2 = z * z
    # coeffs c0..c8 for z^(2n+1) terms: (-1)^n / (n! (2n+1))
    acc = -0.0000016400434629731485  # c8 = -1/(362880*17)
    acc = acc * z2 + (-0.000013227185557021957)  # c7 = -1/75600
    acc = acc * z2 + 0.00010683760683760684   # c6 = 1/9360
    acc = acc * z2 + (-0.0007575757575757576)  # c5 = -1/1320
    acc = acc * z2 + 0.004629629629629629     # c4 = 1/216
    acc = acc * z2 + (-0.023809523809523808)  # c3 = -1/42
    acc = acc * z2 + 0.1                        # c2 = 1/10
    acc = acc * z2 + (-0.3333333333333333)      # c1 = -1/3
    acc = acc * z2 + 1.0                        # c0
    return C * z * acc


@triton.jit
def _erf_large(z):
    # A&S 7.1.26 for |z|>1.0; here erf(z) is large so 1-poly*exp has no cancellation.
    sign = tl.where(z < 0, -1.0, 1.0)
    ax = tl.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496337 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * tl.exp(-ax * ax))


@triton.jit
def _erf_hybrid(z):
    small = tl.abs(z) <= 1.0
    e_small = _erf_small(z)
    e_large = _erf_large(z)
    return tl.where(small, e_small, e_large)


@triton.jit
def _gelu_exact(x):
    SQRT2 = 1.4142135623730951
    return 0.5 * x * (1.0 + _erf_hybrid(x * (1.0 / SQRT2)))


@triton.jit
def _avgpool_gelu_kernel(X, Out,
                         N, C, Lout,
                         BL_C: tl.constexpr, BL_LO: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_lo = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_c = pid_c * BL_C + tl.arange(0, BL_C)
    offs_lo = pid_lo * BL_LO + tl.arange(0, BL_LO)
    lo2 = offs_lo * 2

    c_mask = offs_c < C
    lo_mask = offs_lo < Lout
    mask2d = c_mask[:, None] & lo_mask[None, :]

    x_base = X + (pid_n * C + offs_c[:, None]) * Lout * 2 + lo2[None, :]
    e0 = tl.load(x_base, mask=mask2d, other=0.0)
    e1 = tl.load(x_base + 1, mask=mask2d, other=0.0)
    avg = (e0 + e1) * 0.5
    y = _gelu_exact(avg)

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
        _avgpool_gelu_kernel[grid](x, out, N, C, Lout, BL_C, BL_LO)
        return out
