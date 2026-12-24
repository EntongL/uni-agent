import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_f32(x):
    # Abramowitz & Stegun 7.1.26 rational approx, |err| < 1.5e-7 (fp64),
    # ~7.5e-7 abs in fp32. Sign-symmetric. Avoids backend tl.math.erf which is
    # observed inaccurate on this target.
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    a1 = 0.254829592
    a2 = -0.284496336
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    # (((((a5 t + a4) t + a3) t + a2) t + a1) t) t
    p = a5
    p = p * t + a4
    p = p * t + a3
    p = p * t + a2
    p = p * t + a1
    p = p * t
    poly = 1.0 - p * tl.exp(-(ax * ax))
    return sign * poly


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr,          # input  (N*C*L) contiguous
    o_ptr,          # output (N*C*Lp) contiguous, Lp = L // 2 (kernel=2,stride=2)
    N, C, L, Lp,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    total_out = N * C * Lp

    n = offs // (C * Lp)
    rem = offs % (C * Lp)
    c = rem // Lp
    po = rem % Lp

    base_in = (n * C + c) * L
    in_off0 = base_in + po * 2 + 0
    in_off1 = base_in + po * 2 + 1

    mask = offs < total_out
    v0 = tl.load(x_ptr + in_off0, mask=mask, other=0.0)
    v1 = tl.load(x_ptr + in_off1, mask=mask, other=0.0)

    avg = (v0 + v1) * 0.5

    # exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    SINV2 = 0.70710678118654752440  # 1/sqrt(2)
    e = _erf_f32(avg * SINV2)
    y = avg * 0.5 * (1.0 + e)

    tl.store(o_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        Lp = L // 2  # kernel_size=2, stride=2, no pad, L divisible
        out = torch.empty((N, C, Lp), device=x.device, dtype=x.dtype)

        total = N * C * Lp
        BLK = 128
        grid = (triton.cdiv(total, BLK),)
        _avgpool1d_gelu_kernel[grid](x, out, N, C, L, Lp, BLK=BLK)
        return out
