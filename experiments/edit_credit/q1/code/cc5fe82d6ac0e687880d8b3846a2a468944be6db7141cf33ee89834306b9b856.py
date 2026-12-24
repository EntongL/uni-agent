import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dim1_max_scale_kernel(x_ptr, maxp, out_ptr, B, C, H, W,
                           s,
                           NTOT, NCH):
    pid = tl.program_id(0)
    HW = H * W

    # Phase A: per-(b,h,w) max over the channel (dim 1) axis.
    # One program per (b,h,w) position; no min() guard needed (pid < NTOT).
    b = pid // HW
    hw = pid % HW
    h = hw // W
    w = hw % W
    base = x_ptr + b * C * HW + h * W + w
    stride = HW
    m = tl.full((), float('-inf'), dtype=tl.float32)
    for i in range(C):
        v = tl.load(base + i * stride).to(tl.float32)
        m = tl.maximum(m, v)
    tl.store(maxp + pid, m)

    # Phase B: fixed-grid tile loop over all (b,c,h,w) elements.
    # Loop tiles with tl.num_programs(0); no min() wrap, no double write.
    for e in range(pid, NCH, tl.num_programs(0)):
        b2 = e // (C * HW)
        rem = e % (C * HW)
        c2 = rem // HW
        h2 = (rem % HW) // W
        w2 = (rem % HW) % W
        maxoff = b2 * HW + h2 * W + w2
        xv = tl.load(x_ptr + e).to(tl.float32)
        mm = tl.load(maxp + maxoff)
        yv = xv * (s * mm)
        tl.store(out_ptr + e, yv.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        NTOT = B * HW          # one program per (b, h, w) position
        NCH = B * C * HW       # total number of elements
        out = torch.empty_like(x)
        maxp = torch.empty((NTOT,), device=x.device, dtype=torch.float32)
        _dim1_max_scale_kernel[(NTOT,)](
            x, maxp, out, B, C, H, W,
            float(self.scaling_factor),
            NTOT, NCH)
        return out
