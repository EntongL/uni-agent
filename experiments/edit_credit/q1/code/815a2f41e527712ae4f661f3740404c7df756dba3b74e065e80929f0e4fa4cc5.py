import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_add_rowmajor_kernel(xp, yp, op, R, C,
                                BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """
    Inputs A,B are contiguous 2D [R, C] row-major.
    out[t] = sum over r of nan_as_zero(A[r, t] + B[r, t]),  t in [0, C).
    One program handles one contiguous BLOCK_C block of output columns.
    """
    pid = tl.program_id(0)
    c0 = pid * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)
    offs_r = tl.arange(0, BLOCK_R)
    cmask = offs_c < C
    mask2d = (offs_r[:, None] < R) & (cmask[None, :])
    xp2d = xp + offs_r[:, None] * C + offs_c[None, :]
    yp2d = yp + offs_r[:, None] * C + offs_c[None, :]
    x = tl.load(xp2d, mask=mask2d, other=0.0)
    y = tl.load(yp2d, mask=mask2d, other=0.0)
    v = x + y
    v = tl.where(tl.isnan(v), 0.0, v)
    acc = tl.sum(v, axis=0)
    tl.store(op + offs_c, acc, mask=cmask)


@triton.jit
def _nansum_add_colmajor_kernel(xp, yp, op, R, C,
                                BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """
    Inputs A,B contiguous 2D [R, C] row-major.
    out[i] = sum over c of nan_as_zero(A[i, c] + B[i, c]),  i in [0, R).
    One program handles one contiguous BLOCK_R block of output rows.
    """
    pid = tl.program_id(0)
    r0 = pid * BLOCK_R
    offs_r = r0 + tl.arange(0, BLOCK_R)
    offs_c = tl.arange(0, BLOCK_C)
    rmask = offs_r < R
    mask2d = (rmask[:, None]) & (offs_c[None, :] < C)
    xp2d = xp + offs_r[:, None] * C + offs_c[None, :]
    yp2d = yp + offs_r[:, None] * C + offs_c[None, :]
    x = tl.load(xp2d, mask=mask2d, other=0.0)
    y = tl.load(yp2d, mask=mask2d, other=0.0)
    v = x + y
    v = tl.where(tl.isnan(v), 0.0, v)
    acc = tl.sum(v, axis=1)
    tl.store(op + offs_r, acc, mask=rmask)


def _pow2(n):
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
            _nansum_add_rowmajor_kernel[(1,)](x2, y2, tmp, 1, 1,
                                              BLOCK_R=1, BLOCK_C=1)
            return tmp.reshape(())

        # canonical reference path: 1-D, scalar=0 -> torch.nansum(x, 0) == sum
        if nd == 1:
            n = shape[0]
            if n == 0:
                return torch.empty(shape[1:], device=dev, dtype=dtype)
            out = torch.empty((n,), device=dev, dtype=dtype)
            blk = _pow2(max(1, n))
            _nansum_add_rowmajor_kernel[(1,)](x, y, out, n, 1,
                                              BLOCK_R=blk, BLOCK_C=1)
            return out.reshape(shape[1:])

        # higher-dim robustness: reduce over the given axis, collapse the rest
        s = self.scalar
        if s is None:
            s = 0
        if s < 0:
            s += nd
        axis = s
        rest = list(shape)
        del rest[axis]
        out_shape = tuple(rest)
        if axis == 0:
            # reduce dim0 -> row-major kernel over C = prod(rest)
            C = 1
            for d in out_shape:
                C *= d
            A = x.reshape(-1, C)
            B = y.reshape(-1, C)
            R = A.shape[0]
            out = torch.empty((C,), device=dev, dtype=dtype)
            if C == 0:
                return out.reshape(out_shape)
            BC = 1
            grid = (C,)
            _nansum_add_rowmajor_kernel[grid](A, B, out, R, C,
                                              BLOCK_R=_pow2(max(1, R)),
                                              BLOCK_C=BC)
            return out.reshape(out_shape)
        else:
            # reduce a trailing axis: view as [R, C] with C = prod(shape[axis:])
            C = 1
            for d in shape[axis:]:
                C *= d
            R = 1
            for d in shape[:axis]:
                R *= d
            A = x.reshape(R, C)
            B = y.reshape(R, C)
            out = torch.empty((R,), device=dev, dtype=dtype)
            if R == 0:
                return out.reshape(out_shape)
            grid = (R,)
            _nansum_add_colmajor_kernel[grid](A, B, out, R, C,
                                              BLOCK_R=1,
                                              BLOCK_C=_pow2(max(1, C)))
            return out.reshape(out_shape)
