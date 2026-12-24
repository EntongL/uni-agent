import math
import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_reduce_last_kernel(xp, yp, op, R, C,
                               BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """
    Inputs A,B contiguous 2D [R, C] row-major; C is the contiguous inner dim.
    out[i] = sum over c of nan_as_zero(A[i, c] + B[i, c]),  i in [0, R).
    Each program handles one contiguous BLOCK_R block of output rows and loops
    over the reduction (last) dim with BLOCK_C-wide tiles.  The whole reduction
    is a single kernel launch regardless of tensor rank / chosen axis.
    """
    pid = tl.program_id(0)
    r0 = pid * BLOCK_R
    offs_r = r0 + tl.arange(0, BLOCK_R)
    rmask = offs_r < R
    offs_c = tl.arange(0, BLOCK_C)
    acc = tl.zeros((BLOCK_R,), dtype=xp.dtype.element_ty)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + offs_c
        mask2d = (rmask[:, None]) & (c[None, :] < C)
        xp2d = xp + offs_r[:, None] * C + c[None, :]
        yp2d = yp + offs_r[:, None] * C + c[None, :]
        x = tl.load(xp2d, mask=mask2d, other=0.0)
        y = tl.load(yp2d, mask=mask2d, other=0.0)
        v = x + y
        v = tl.where(v != v, 0.0, v)  # NaN -> 0 (inf and finite preserved)
        acc += tl.sum(v, axis=1)
    tl.store(op + offs_r, acc, mask=rmask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        shape = x.shape
        nd = len(shape)
        dev = x.device
        dtype = x.dtype

        # Normalize the requested reduction axis to [0, nd).
        s = self.scalar
        if s is None:
            s = 0
        if s < 0:
            s += nd
        axis = s

        # dims kept (reduced axis removed) and the permute order that moves the
        # reduced axis to the last position, so the whole op reduces the
        # contiguous inner dim of one [R, C] row-major view.
        dims = list(range(nd))
        kept = dims[:axis] + dims[axis + 1:]
        order = kept + [axis]
        shp = tuple(shape)

        if nd == 0:
            A = x.reshape(1, 1)
            B = y.reshape(1, 1)
            R = 1
            C = 1
            out_shape = ()
        elif nd == 1:
            A = x.reshape(1, shape[0])
            B = y.reshape(1, shape[0])
            R = 1
            C = shape[0]
            out_shape = ()
        else:
            A = x.permute(order).reshape(-1, shape[axis]).contiguous()
            B = y.permute(order).reshape(-1, shape[axis]).contiguous()
            C = shape[axis]
            R = math.prod(shape) // C
            out_shape = shp[:axis] + shp[axis + 1:]

        out = torch.empty((R,), device=dev, dtype=dtype)
        if R == 0 or C == 0:
            out.zero_()
            return out.reshape(out_shape)

        BC = _next_pow2(C)
        BRp2 = _next_pow2(R)
        BR = 64 if BRp2 > 64 else BRp2
        grid = (triton.cdiv(R, BR),)
        _nansum_reduce_last_kernel[grid](A, B, out, R, C,
                                         BLOCK_R=BR, BLOCK_C=BC)
        return out.reshape(out_shape)
