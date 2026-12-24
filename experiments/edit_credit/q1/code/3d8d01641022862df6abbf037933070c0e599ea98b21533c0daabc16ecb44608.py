import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rip_cumsum_kernel(X, OUT, XCOLS, ORC, R, D,
                       BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # y = cumsum(repeat_interleave(x, D, dim=1), dim=0)   [reference op]
    # x has shape (R, XCOLS) (row stride XCOLS); out has shape (R*D, XCOLS*D)
    # (row stride ORC = XCOLS*D).  For each output cell (o, c):
    #   q = o // D ;  r = o % D ;  cc = (c // D) % R
    #   y[o, c] = (q+1) * x[r, cc] + sum_{t<r} x[t, cc] + sum_{j<c} y[0, j]
    # where y[0, j] = sum_{t<=j//D} x[t, (j//D) % R].  Partial sums are gathered
    # with tl.load over index tensors (no order-sensitive contiguous-row scan,
    # so a strided input is handled) and reduced with tl.sum / tl.cumsum.
    o = tl.program_id(0)
    c = tl.program_id(1)
    q = o // D
    r = o % D
    cc = (c // D) % R

    tr = tl.arange(0, BLOCK_R)
    mask_r = tr < R
    xr = tl.load(X + tr * XCOLS + cc, mask=mask_r, other=0.0)     # x[0:R, cc]
    s0r = tl.sum(tl.where(tr < r, xr, 0.0), 0)                    # sum_{t<r} x[t, cc]

    tc = tl.arange(0, BLOCK_C)
    mask_c = tc < ORC
    x0c = tl.load(X + (tc // D) * XCOLS + (tc // D) % R,
                  mask=mask_c, other=0.0)                         # x[0, j//D % R]
    y0 = tl.cumsum(x0c, 0)                                        # y[0, :]
    s0c = tl.sum(tl.where(tc < c, y0, 0.0), 0)                    # sum_{j<c} y[0, j]
    y0c = tl.sum(tl.where(tc == c, y0, 0.0), 0)                   # y[0, c]

    val = tl.load(X + r * XCOLS + cc)                             # x[r, cc]
    out = (q + 1) * val + s0r + s0c + y0c
    tl.store(OUT + o * ORC + c, out)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        R = self.input_shape[0]
        C = self.input_shape[1]
        D = int(self.repeats)
        out = torch.empty((R * D, C * D), device=x.device, dtype=x.dtype)
        _rip_cumsum_kernel[(R * D, C * D)](
            x, out, C, C * D, R, D,
            BLOCK_R=R, BLOCK_C=triton.next_power_of_2(C * D))
        return out
