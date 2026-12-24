import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_log_softmax_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    num_features,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < num_features
    x = tl.load(x_ptr + row * num_features + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)

    # Phase 1: per-row max of acos(x).  acos is monotone decreasing, so the
    # max acos is at the min x.  Compute acos(x) for the max using a
    # Newton-corrected arctan2.
    minx = tl.min(x, axis=0)
    smax = tl.sqrt(tl.maximum(1.0 - minx * minx, 0.0))
    denom = tl.abs(minx) + tl.abs(smax)
    t = tl.where(denom > 0.0, (smax / minx) / (denom + 1.0), 0.0)
    t2 = t * t
    # arctan(t), |t| <= 0.5  (Ryden 2012)
    p = t * (0.999786536 + t2 * (-0.332815576 + t2 * (0.187293244 + t2 * (-0.120753557 + t2 * (0.067088186 + t2 * (-0.022262117 + t2 * 0.003688794))))))
    # arctan2(smax, minx) = 2*arctan(smax/(minx+denom))
    amax = 2.0 * p

    # Phase 2: shifted term acos(x) - amax, computed via a series around
    # minx to avoid catastrophic cancellation.
    dx = x - minx
    d1 = -1.0 / smax
    d2 = minx / (smax * smax * smax)
    d3 = (1.0 - 2.0 * minx * minx) / (smax * smax * smax * smax * smax)
    d4 = (3.0 * minx - 4.0 * minx * minx * minx) / (smax * smax * smax * smax * smax * smax * smax)
    d5 = (3.0 - 30.0 * minx * minx + 8.0 * minx * minx * minx * minx) / (smax * smax * smax * smax * smax * smax * smax * smax * smax)
    a_shift = (d1 * dx + d2 * dx * dx + d3 * dx * dx * dx
               + d4 * dx * dx * dx * dx + d5 * dx * dx * dx * dx * dx)
    e = tl.exp(a_shift)
    ssum = tl.sum(e, axis=0)
    out = a_shift - tl.log(ssum)
    tl.store(out_ptr + row * num_features + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        num_features = x.shape[1]
        _acos_log_softmax_kernel[(batch_size,)](
            x,
            out,
            batch_size,
            num_features,
            BLOCK=triton.next_power_of_2(num_features),
        )
        return out
