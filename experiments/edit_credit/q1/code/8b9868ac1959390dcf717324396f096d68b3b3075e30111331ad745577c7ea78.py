import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan(y, x):
    # atan2(y, x) via quadrant correction + Ryden polynomial for |y/x| <= 1
    ax = tl.abs(x)
    ay = tl.abs(y)
    t = tl.where(ax >= ay, ay / ax, ax / ay)
    t2 = t * t
    # Ryden 2012 polynomial for atan(t), |t| <= 1
    p = t * (0.999786536 + t2 * (-0.332815576 + t2 * (0.187293244
        + t2 * (-0.120753557 + t2 * (0.067088186 + t2 * (-0.022262117
        + t2 * 0.003688794)))))
    # atan(t) ~ p when t <= 1; correction for the swapped quadrant
    p = tl.where(ax >= ay, p, 1.57079632679489661923 - p)
    # apply signs
    p = tl.where(x < 0, 3.14159265358979323846 - p, p)
    p = tl.where(y < 0, -p, p)
    return p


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
    # acos(x) = atan2(sqrt(1 - x^2), x)
    s = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    a = _atan(s, x)
    m = tl.max(a, axis=0)
    e = tl.exp(a - m)
    ssum = tl.sum(e, axis=0)
    out = tl.log(e) - tl.log(ssum)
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
