import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos(x):
    # Stable acos via Chebyshev series on half-range.
    # t = 2*asin(x/2) in [0, pi/2]; acos(x) = pi/2 - t.
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    z = xc * 0.5
    sgn = tl.where(z >= 0.0, 1.0, -1.0)
    az = tl.abs(z)
    # Chebyshev nodes on [0, 1]
    c0 = 0.0625
    c1 = 0.1875
    c2 = 0.3125
    c3 = 0.4375
    c4 = 0.5625
    c5 = 0.6875
    c6 = 0.8125
    c7 = 0.9375
    # coefficients for asin(x)
    a0 = 0.0
    a1 = 0.5000000000000000
    a2 = 0.016666666666666666
    a3 = 0.0008333333333333334
    a4 = 0.000052083333333333336
    a5 = 0.0000032552083333333335
    a6 = 0.0000002170138888888889
    a7 = 0.000000015503846153846155
    # T_k(2z-1)
    t = 2.0 * az - 1.0
    t0 = 1.0
    t1 = t
    t2 = 2.0 * t * t1 - t0
    t3 = 2.0 * t * t2 - t1
    t4 = 2.0 * t * t3 - t2
    t5 = 2.0 * t * t4 - t3
    t6 = 2.0 * t * t5 - t4
    t7 = 2.0 * t * t6 - t5
    # Lagrange interpolation of asin at nodes
    p = (a0 * (az - c1) * (az - c2) * (az - c3) * (az - c4) * (az - c5) * (az - c6) * (az - c7) / ((c0 - c1) * (c0 - c2) * (c0 - c3) * (c0 - c4) * (c0 - c5) * (c0 - c6) * (c0 - c7))
        + a1 * (az - c0) * (az - c2) * (az - c3) * (az - c4) * (az - c5) * (az - c6) * (az - c7) / ((c1 - c0) * (c1 - c2) * (c1 - c3) * (c1 - c4) * (c1 - c5) * (c1 - c6) * (c1 - c7))
        + a2 * (az - c0) * (az - c1) * (az - c3) * (az - c4) * (az - c5) * (az - c6) * (az - c7) / ((c2 - c0) * (c2 - c1) * (c2 - c3) * (c2 - c4) * (c2 - c5) * (c2 - c6) * (c2 - c7))
        + a3 * (az - c0) * (az - c1) * (az - c2) * (az - c4) * (az - c5) * (az - c6) * (az - c7) / ((c3 - c0) * (c3 - c1) * (c3 - c2) * (c3 - c4) * (c3 - c5) * (c3 - c6) * (c3 - c7))
        + a4 * (az - c0) * (az - c1) * (az - c2) * (az - c3) * (az - c5) * (az - c6) * (az - c7) / ((c4 - c0) * (c4 - c1) * (c4 - c2) * (c4 - c3) * (c4 - c5) * (c4 - c6) * (c4 - c7))
        + a5 * (az - c0) * (az - c1) * (az - c2) * (az - c3) * (az - c4) * (az - c6) * (az - c7) / ((c5 - c0) * (c5 - c1) * (c5 - c2) * (c5 - c3) * (c5 - c4) * (c5 - c6) * (c5 - c7))
        + a6 * (az - c0) * (az - c1) * (az - c2) * (az - c3) * (az - c4) * (az - c5) * (az - c7) / ((c6 - c0) * (c6 - c1) * (c6 - c2) * (c6 - c3) * (c6 - c4) * (c6 - c5) * (c6 - c7))
        + a7 * (az - c0) * (az - c1) * (az - c2) * (az - c3) * (az - c4) * (az - c5) * (az - c6) / ((c7 - c0) * (c7 - c1) * (c7 - c2) * (c7 - c3) * (c7 - c4) * (c7 - c5) * (c7 - c6)))
    t = 2.0 * sgn * p
    return 1.5707963267948966 - t


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, n_cols, stride_row,
                             BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride_row + offs, mask=mask)
    a = _acos(x)
    a = tl.where(mask, a, float('-inf'))
    amax = tl.max(a, axis=0)
    e = tl.exp(a - amax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = tl.log(e / s)
    tl.store(out_ptr + row * stride_row + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if self.dim == 1:
            n_rows, n_cols = x.shape
            BLOCK = triton.next_power_of_2(n_cols)
            _acos_log_softmax_kernel[(n_rows,)](
                x, out, n_cols, n_cols, BLOCK=BLOCK,
            )
        else:
            n_cols, n_rows = x.shape
            BLOCK = triton.next_power_of_2(n_rows)
            _acos_log_softmax_kernel[(n_cols,)](
                x, out, n_rows, n_rows, BLOCK=BLOCK,
            )
        return out
