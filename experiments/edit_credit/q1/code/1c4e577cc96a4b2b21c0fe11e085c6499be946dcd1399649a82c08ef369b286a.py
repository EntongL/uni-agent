import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos(x):
    # Stable acos via Lagrange interpolation of asin on Chebyshev nodes.
    # t = 2*asin(x/2) in [-pi/2, pi/2]; acos(x) = pi/2 - t.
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
    # asin values at the nodes
    a0 = 0.06278326969858188
    a1 = 0.1887053760375634
    a2 = 0.3178400724628519
    a3 = 0.4510196396003769
    a4 = 0.5900324425439673
    a5 = 0.7368482355236944
    a6 = 0.8947778428814088
    a7 = 1.0631846898523555
    # Lagrange basis L_i(az) = prod_{j != i} (c_j - az)/(c_j - c_i)
    # = prod_{j != i} (c_j - az) / prod_{j != i} (c_j - c_i)
    num0 = (c1 - az) * (c2 - az) * (c3 - az) * (c4 - az) * (c5 - az) * (c6 - az) * (c7 - az)
    num1 = (c0 - az) * (c2 - az) * (c3 - az) * (c4 - az) * (c5 - az) * (c6 - az) * (c7 - az)
    num2 = (c0 - az) * (c1 - az) * (c3 - az) * (c4 - az) * (c5 - az) * (c6 - az) * (c7 - az)
    num3 = (c0 - az) * (c1 - az) * (c2 - az) * (c4 - az) * (c5 - az) * (c6 - az) * (c7 - az)
    num4 = (c0 - az) * (c1 - az) * (c2 - az) * (c3 - az) * (c5 - az) * (c6 - az) * (c7 - az)
    num5 = (c0 - az) * (c1 - az) * (c2 - az) * (c3 - az) * (c4 - az) * (c6 - az) * (c7 - az)
    num6 = (c0 - az) * (c1 - az) * (c2 - az) * (c3 - az) * (c4 - az) * (c5 - az) * (c7 - az)
    num7 = (c0 - az) * (c1 - az) * (c2 - az) * (c3 - az) * (c4 - az) * (c5 - az) * (c6 - az)
    den0 = (c1 - c0) * (c2 - c0) * (c3 - c0) * (c4 - c0) * (c5 - c0) * (c6 - c0) * (c7 - c0)
    den1 = (c0 - c1) * (c2 - c1) * (c3 - c1) * (c4 - c1) * (c5 - c1) * (c6 - c1) * (c7 - c1)
    den2 = (c0 - c2) * (c1 - c2) * (c3 - c2) * (c4 - c2) * (c5 - c2) * (c6 - c2) * (c7 - c2)
    den3 = (c0 - c3) * (c1 - c3) * (c2 - c3) * (c4 - c3) * (c5 - c3) * (c6 - c3) * (c7 - c3)
    den4 = (c0 - c4) * (c1 - c4) * (c2 - c4) * (c3 - c4) * (c5 - c4) * (c6 - c4) * (c7 - c4)
    den5 = (c0 - c5) * (c1 - c5) * (c2 - c5) * (c3 - c5) * (c4 - c5) * (c6 - c5) * (c7 - c5)
    den6 = (c0 - c6) * (c1 - c6) * (c2 - c6) * (c3 - c6) * (c4 - c6) * (c5 - c6) * (c7 - c6)
    den7 = (c0 - c7) * (c1 - c7) * (c2 - c7) * (c3 - c7) * (c4 - c7) * (c5 - c7) * (c6 - c7)
    p = (a0 * num0 / den0 + a1 * num1 / den1 + a2 * num2 / den2 + a3 * num3 / den3
         + a4 * num4 / den4 + a5 * num5 / den5 + a6 * num6 / den6 + a7 * num7 / den7)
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
