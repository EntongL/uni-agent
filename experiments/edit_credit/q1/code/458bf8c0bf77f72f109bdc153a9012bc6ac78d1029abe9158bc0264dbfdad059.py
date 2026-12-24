import torch
import triton
import triton.language as tl


def _nan0(v):
    # NaN-only zero-out, robust across the Ascend Triton dialect:
    #   v != v        -> NaN only (inf == inf, so inf is NOT flagged)
    #   bitcast(v)!=0 -> finite-only magnitude test, never flags inf (its bit
    #                    pattern is nonzero) nor any finite value, and needs
    #                    no reciprocal / division.  AND of the two isolates
    #                    NaN (exp=all-ones, mantissa!=0) and keeps +inf/-inf.
    bv = tl.cast(v, tl.int32, bitcast=True)
    is_nan = (v != v) & (bv != 0)
    return tl.where(is_nan, 0.0, v)


@triton.jit
def _nansum_add_kernel(xp, yp, op, R, C,
                       BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """
    Inputs A,B are contiguous 2D [R, C] row-major (C = contiguous inner dim).
    out[t] = sum over r of nan_as_zero(A[r, t] + B[r, t]),  t in [0, C).
    Each program handles one contiguous BLOCK_C block of output columns and
    loops over the reduction rows with BLOCK_R-wide tiles.
    """
    pid = tl.program_id(0)
    c0 = pid * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    offs_r = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_C,), dtype=xp.dtype.element_ty)
    for r0 in range(0, R, BLOCK_R):
        r = r0 + offs_r
        mask2d = (r[:, None] < R) & (cmask[None, :])
        xp2d = xp + r[:, None] * C + offs_c[None, :]
        yp2d = yp + r[:, None] * C + offs_c[None, :]
        x = tl.load(xp2d, mask=mask2d, other=0.0)
        y = tl.load(yp2d, mask=mask2d, other=0.0)
        v = _nan0(x + y)
        acc += tl.sum(v, axis=0)
    tl.store(op + offs_c, acc, mask=cmask)


@triton.jit
def _nansum_reduce_axis1_kernel(xp, yp, op, R, C,
                                BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """
    Inputs A,B contiguous 2D [R, C] row-major. out[i] = sum over c of
    nan_as_zero(A[i, c] + B[i, c]),  i in [0, R).  out shape [R].
    Each program handles one contiguous BLOCK_R block of output rows and loops
    over the reduction columns with BLOCK_C-wide tiles.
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
        v = _nan0(x + y)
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

        if nd == 0:
            x2 = x.reshape(1)
            y2 = y.reshape(1)
            tmp = torch.empty((1,), device=dev, dtype=dtype)
            _nansum_add_kernel[(1,)](x2, y2, tmp, 1, 1,
                                     BLOCK_R=1, BLOCK_C=1)
            return tmp.reshape(())

        if nd == 1:
            n = shape[0]
            if n == 0:
                return torch.empty(shape[1:], device=dev, dtype=dtype)
            out = torch.empty((n,), device=dev, dtype=dtype)
            _nansum_add_kernel[(1,)](x, y, out, n, 1,
                                     BLOCK_R=_next_pow2(n), BLOCK_C=1)
            return out.reshape(shape[1:])

        s = self.scalar
        if s is None:
            s = 0
        if s < 0:
            s += nd
        axis = s

        if axis == 0:
            C = 1
            for d in shape[1:]:
                C *= d
            out_shape = shape[1:]
            R = x.shape[0]
            A = x.reshape(R, C)
            B = y.reshape(R, C)
            out = torch.empty((C,), device=dev, dtype=dtype)
            if C == 0:
                return out.reshape(out_shape)
            _nansum_add_kernel[(C,)](A, B, out, R, C,
                                     BLOCK_R=_next_pow2(1), BLOCK_C=1)
            return out.reshape(out_shape)
        else:
            C = 1
            for d in shape[axis:]:
                C *= d
            R = 1
            for d in shape[:axis]:
                R *= d
            out_shape = shape[:axis] + shape[axis + 1:]
            A = x.reshape(R, C)
            B = y.reshape(R, C)
            out = torch.empty((R,), device=dev, dtype=dtype)
            if R == 0:
                return out.reshape(out_shape)
            _nansum_reduce_axis1_kernel[(R,)](A, B, out, R, C,
                                              BLOCK_R=1,
                                              BLOCK_C=_next_pow2(C))
            return out.reshape(out_shape)
