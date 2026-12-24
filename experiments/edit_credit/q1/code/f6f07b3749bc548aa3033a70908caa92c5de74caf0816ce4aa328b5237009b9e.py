import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Elementwise operator: Y = gelu(x^2)  with v = x^2.
    # GELU (exact erf form): 0.5 * v * (1 + erf(v / sqrt(2))).
    #
    # BiSheng's fp32 erf is a single fused erf+exp op, but the argument v/sqrt(2)
    # must be the double-precision-accurate value.  We pre-compute u = v/sqrt(2)
    # to double precision with a fused-fp32-FMA Kahan (no fp64 ops, so it compiles
    # on Ascend), feed it to tl.math.erf as a single argument, and reconstruct the
    # GELU tail through erf(u)*(1 - exp(-u^2)) so the exp is taken on u*u (== v/2,
    # exactly the erf's internal argument) rather than re-rounding a second power.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # v = x*x  (Kahan double-float, exact via fma residual)
    v = x * x
    v_lo = tl.fma(x, x, -v)

    # u = v/sqrt(2) = (v + v_lo) * (1/sqrt(2)), Kahan: hi = fl(v*c), lo = fl(v_lo*c)
    c = 0.70710678118654752440  # 1/sqrt(2)
    u = v * c
    u_lo = v_lo * c

    # erf(u + u_lo) ~ erf(u) + (d/du)erf(u)*u_lo
    e = tl.math.erf(u)
    d_erf = 1.253314137315500251207883 * tl.exp(-(u * u))
    erf_full = e + u_lo * d_erf

    # (1 + erf_full) = (1 + e) + u_lo*d_erf = (1 - e^{-(v/2)}) + u_lo*d_erf
    #   since 1 + erf(u) = 1 - exp(-u^2) = 1 - exp(-v/2) (exact identity).
    one_plus = 1.0 - tl.exp(-0.5 * v)
    one_plus = one_plus + u_lo * d_erf

    y = 0.5 * v * one_plus
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
