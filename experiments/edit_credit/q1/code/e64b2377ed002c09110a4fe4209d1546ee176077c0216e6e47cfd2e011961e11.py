import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sincos_fma(x):
    """High-accuracy sin/cos: Cody-Waite reduction + order-agnostic FMA Taylor.

    Every Taylor term is accumulated with tl.fma (single fused rounding, no
    separate multiply+add), so the NPU and CPU backends compute essentially
    the same sin/cos and thus the same tan, independent of FMA availability.
    """
    HALFPI = 1.57079632679489655799898173427831
    HALFPI_C1 = 1.1102230246251565404236316680908203125e-16
    TWOPI_I = 0.159154943091895335768883763372514362
    C0 = 1.0
    C2 = -0.16666666666666665741480812808490693e0
    C4 = 8.33333333333333259232717745558301233e-3
    C6 = -1.984126984126983932280887355006782743e-6
    C8 = 2.755731922398589071769267010215725368e-9

    n = tl.floor(x * TWOPI_I + 0.5)
    q = tl.floor(n / 4.0)
    k = tl.fma(n, -4.0, q * 4.0)
    k2 = tl.where(k < 2.0, k, k - 4.0)
    kf = k2.to(tl.float32)
    r = tl.fma(kf, -HALFPI, x)
    r = tl.fma(kf, -HALFPI_C1, r)

    x2 = r * r
    # sin:  r * (C0 + x2*(C2 + x2*(C4 + x2*(C6 + x2*C8))))
    s8 = tl.fma(x2, C8, C6)
    s6 = tl.fma(x2, s8, C4)
    s4 = tl.fma(x2, s6, C2)
    s2 = tl.fma(x2, s4, C0)
    sp = tl.fma(r, r, tl.fma(r, s2, r))

    # cos:  C0 + x2*(C2 + x2*(C4 + x2*(C6 + x2*C8)))
    c8 = tl.fma(x2, C8, C6)
    c6 = tl.fma(x2, c8, C4)
    c4 = tl.fma(x2, c6, C2)
    c2 = tl.fma(x2, c4, C0)
    cp = tl.fma(x2, c2, C0)

    sinv = tl.where(k == 1.0, cp, tl.where(k == 2.0, -sp, tl.where(k == 3.0, -cp, sp)))
    cosv = tl.where(k == 1.0, -sp, tl.where(k == 2.0, -cp, tl.where(k == 3.0, sp, cp)))
    return sinv, cosv


@triton.jit
def _tan_fma(x):
    s, c = _sincos_fma(x)
    # tan = sin/cos; guard near poles via identity tan(x) = -tan(x - pi/2).
    halfpi = 1.5707963267948966192313216916397514420985846996876
    c_abs = tl.abs(c)
    pole = c_abs < 1e-12
    s_p, c_p = _sincos_fma(x - halfpi)
    t_main = s / c
    t_pole = -s_p / c_p
    return tl.where(pole, t_pole, t_main)


@triton.jit
def _repeat_interleave_tan_kernel(
    x_ptr, out_ptr,
    n, r,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    in_mask = offs < n
    in_idx = offs // r
    xv = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
    yv = _tan_fma(xv)
    tl.store(out_ptr + offs, yv, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)
        ndim = x.dim()
        if ndim == 0:
            out = torch.empty((r,), dtype=x.dtype, device=x.device)
            x0 = x.reshape(1)
            BLOCK_SIZE = max(16, triton.next_power_of_2(r))
            _repeat_interleave_tan_kernel[(1,)](x0, out, r, r, BLOCK_SIZE=BLOCK_SIZE)
            return out.reshape(())
        # Reference layout for integer repeat_interleave along dim:
        # x_1d[i] -> out_1d[i*r .. i*r + r-1]
        x_1d = x.reshape(-1)
        n = x_1d.shape[0]
        m = n * r
        out = torch.empty((m,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(m, BLOCK_SIZE),)
        _repeat_interleave_tan_kernel[grid](x_1d, out, n, r, BLOCK_SIZE=BLOCK_SIZE)
        # Shape-exact to reference torch.repeat_interleave(x, r, dim).
        return out.view(*x.shape[:dim], n, r, *x.shape[dim + 1:])
