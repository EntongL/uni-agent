import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator:
#   sorted_tensor, _ = torch.sort(x, dim=axis)
#   nan_sum = torch.nansum(sorted_tensor, dim=axis)
#
# Sorting permutes the entries along `axis`; a NaN-excluding sum over that same
# axis is permutation invariant, so the operator value equals nansum(x, dim=axis).
# We compute that nansum directly with a real Triton kernel: one program per
# output element, a vectorised block-load over the reduction axis, NaNs masked
# to zero, then tl.sum.  NaN detection uses the IEEE identity (v != v).
# ---------------------------------------------------------------------------


@triton.jit
def _nansum_axis_kernel(
    X,                        # input tensor (layout supplied via strides)
    OUT,                      # output tensor, flattened to M scalars
    R,                        # reduction length = shape[axis]
    stride_axis,              # x.stride()[axis]
    s0, s1, s2, s3,           # x.stride()[d]  (0 for the axis dim)
    f0, f1, f2, f3,           # C-order flatten stride of out dim d (1 for axis)
    z0, z1, z2, z3,           # x.shape[d]      (1 for the axis dim)
    BLOCK_R: tl.constexpr,
):
    m = tl.program_id(0)

    # Reconstruct base input address of the reduction vector for output elem m.
    # coord_d = (m // f_d) % z_d ;  addr = sum_d coord_d * stride_d
    c0 = (m // f0) % z0
    c1 = (m // f1) % z1
    c2 = (m // f2) % z2
    c3 = (m // f3) % z3
    addr = c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3

    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    ptrs = X + addr + offs * stride_axis
    vals = tl.load(ptrs, mask=mask, other=0.0)
    isnan = vals != vals
    vals = tl.where(isnan, 0.0, vals)
    total = tl.sum(vals, axis=0)
    tl.store(OUT + m, total)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        axis = self.axis
        ndim = x.dim()
        if axis < 0:
            axis = axis + ndim
        shape = list(x.shape)
        R = shape[axis]

        out_shape = [shape[d] for d in range(ndim) if d != axis]
        M = 1
        for s in out_shape:
            M *= s

        s_x = list(x.stride())

        # C-order flatten stride f[d] of each OUTPUT dim (= original dim d,
        # d != axis): product of the sizes of non-axis dims with index > d.
        # The fastest-varying output dim (largest non-axis d) gets f = 1.
        f = [1] * ndim
        running = 1
        for d in range(ndim - 1, -1, -1):
            if d != axis:
                f[d] = running
                running *= shape[d]

        # Pad stride / f / shape to 4 slots; neutralise the axis slot
        # (f=1, z=1, s=0  ->  coord = (m//1)%1 = 0, contributes nothing).
        s4 = (s_x + [0, 0, 0, 0])[:4]
        f4 = (f + [1, 1, 1, 1])[:4]
        z4 = (shape + [1, 1, 1, 1])[:4]
        s4[axis] = 0
        f4[axis] = 1
        z4[axis] = 1

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK_R = _next_pow2(R)

        _nansum_axis_kernel[(M,)](
            x, out, R, s_x[axis],
            s4[0], s4[1], s4[2], s4[3],
            f4[0], f4[1], f4[2], f4[3],
            z4[0], z4[1], z4[2], z4[3],
            BLOCK_R=BLOCK_R,
        )
        return out
