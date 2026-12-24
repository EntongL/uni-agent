import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_nd_kernel(
    x_ptr,
    out_ptr,
    nb0, sb0,
    nb1, sb1,
    nb2, sb2,
    D, sa,
    BLOCK_D: tl.constexpr,
):
    oid = tl.program_id(0)
    t0 = oid
    i2 = t0 % nb2
    t0 = t0 // nb2
    i1 = t0 % nb1
    t0 = t0 // nb1
    i0 = t0

    base = i0 * sb0 + i1 * sb1 + i2 * sb2
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    ptrs = x_ptr + base + offs * sa
    v = tl.load(ptrs, mask=mask, other=0.0)
    nanmask = (v != v)
    v = tl.where(nanmask, 0.0, v)
    s = tl.sum(v, axis=0)
    tl.store(out_ptr + oid, s)


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        nd = x.dim()
        axis = self.axis
        if axis < 0:
            axis = nd + axis

        shp = tuple(x.shape)
        strd = tuple(x.stride())
        D = shp[axis]
        sa = strd[axis]

        # pick the three non-axis dim indices in original order, loop-free.
        if axis == 0:
            d0, d1, d2 = 1, 2, 3
        elif axis == 1:
            d0, d1, d2 = 0, 2, 3
        elif axis == 2:
            d0, d1, d2 = 0, 1, 3
        else:
            d0, d1, d2 = 0, 1, 2

        nb0, sb0 = shp[d0], strd[d0]
        nb1, sb1 = shp[d1], strd[d1]
        nb2, sb2 = shp[d2], strd[d2]

        # output shape = all dims except axis, in order
        if axis == 0:
            out_shape = (shp[1], shp[2], shp[3])
        elif axis == 1:
            out_shape = (shp[0], shp[2], shp[3])
        elif axis == 2:
            out_shape = (shp[0], shp[1], shp[3])
        else:
            out_shape = (shp[0], shp[1], shp[2])
        R = shp[0] * shp[1] * shp[2] * shp[3] // D

        out_vals = torch.empty(R, device=x.device, dtype=x.dtype)

        BLOCK_D = triton.next_power_of_2(D)
        grid = (R,)
        _nansum_nd_kernel[grid](
            x, out_vals,
            nb0, sb0, nb1, sb1, nb2, sb2,
            D, sa,
            BLOCK_D=BLOCK_D,
        )
        return out_vals.reshape(out_shape)
