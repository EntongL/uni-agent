import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_nd_kernel(
    x_ptr,
    out_ptr,
    # three non-axis dims (original relative order), padded with size=1 stride=0
    nb0, sb0,
    nb1, sb1,
    nb2, sb2,
    D, sa,           # reduced dim size and its input stride
    BLOCK_D: tl.constexpr,
):
    oid = tl.program_id(0)
    # decompose oid (row-major over the 3 non-axis dims) into (i0, i1, i2)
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
        shape = list(x.shape)
        strides = list(x.stride())
        D = shape[axis]
        sa = strides[axis]

        non_axis = [d for d in range(nd) if d != axis]
        nb = [shape[d] for d in non_axis]
        sb = [strides[d] for d in non_axis]
        while len(nb) < 3:
            nb.append(1)
            sb.append(0)

        out_shape = shape[:axis] + shape[axis + 1:]
        R = 1
        for s in out_shape:
            R *= s
        out_vals = torch.empty(R, device=x.device, dtype=x.dtype)

        BLOCK_D = triton.next_power_of_2(D)
        grid = (R,)
        _nansum_nd_kernel[grid](
            x, out_vals,
            nb[0], sb[0], nb[1], sb[1], nb[2], sb[2],
            D, sa,
            BLOCK_D=BLOCK_D,
        )
        return out_vals.reshape(out_shape)
