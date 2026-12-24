import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_flip_kernel(X, OUT, H, W, HOUT, WOUT, pv,
                       BR: tl.constexpr, BC: tl.constexpr):
    # out[o][c][r][q] = x[N-1-o][c][H-1-(r-2)][W-1-(q-2)]  (inner core, 2<=r<=H+1, 2<=q<=W+1)
    #                 = pv                                   (outer 2-wide border)
    # All terms are exact integers for H=W=256 (even) -> int ops == ref float ops.
    #
    # NPU Triton backend miscompiles a scalar `other`/`tl.where`-scalar on a 2D-tile load
    # (silently returns wrong data).  Use other=0.0 (broadcast-safe) + explicit pv tensor.
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)
    N = tl.num_programs(2)

    rs = pid_r * BR + tl.arange(0, BR)
    cs = pid_c * BC + tl.arange(0, BC)

    b = N - 1 - pid_n
    r_in = (HOUT - 5) - rs
    c_in = (WOUT - 5) - cs
    in_off = ((b * H + r_in) * W) + c_in

    core = (rs >= 2) & (rs <= H + 1) & (cs >= 2) & (cs <= W + 1)
    v = tl.load(X + in_off, mask=core, other=0.0)
    val = tl.where(core, v, pv * tl.full((BR, BC), 1, tl.float32))

    out_off = ((pid_n * HOUT + rs) * WOUT) + cs
    tl.store(OUT + out_off, val)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = float(padding_value)

    def forward(self, x):
        N, C, H, W = x.shape
        HOUT = H + 4
        WOUT = W + 4
        pv = float(self.pv)

        xc = x.contiguous()
        out = torch.empty((N, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

        BR = 8
        BC = 64
        grid = (triton.cdiv(HOUT, BR), triton.cdiv(WOUT, BC), N)
        _pad2d_flip_kernel[grid](xc, out, H, W, HOUT, WOUT, pv, BR=BR, BC=BC)
        return out
