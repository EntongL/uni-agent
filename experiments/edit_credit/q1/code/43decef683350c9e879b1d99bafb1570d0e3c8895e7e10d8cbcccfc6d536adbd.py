import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_std_sin(x_ptr, y_ptr, R, C, N32, REDUCE_OVER_ROWS):
    o = tl.arange(0, N32)
    n = R
    if REDUCE_OVER_ROWS:
        i = tl.program_id(0)
        b = tl.program_id(1)
        mm = (b * N32 + o) < C
        ptr = x_ptr + i * C + tl.arange(0, R)[:, None] * N32 + (b * N32 + o)[None, :]
        A = tl.load(ptr, mask=mm[None, :], other=0.0)
        B = tl.load(ptr, mask=mm[None, :], other=0.0) * A
        s1 = tl.sum(tl.where(mm[None, :], A, 0.0))
        s2 = tl.sum(tl.where(mm[None, :], B, 0.0))
        yptr = y_ptr + i * ((C + N32 - 1) // N32) + b
    else:
        i = tl.program_id(0)
        mm = o < C
        ptr = x_ptr + i * C + o
        A = tl.load(ptr, mask=mm, other=0.0)
        B = tl.load(ptr, mask=mm, other=0.0) * A
        s1 = tl.sum(tl.where(mm, A, 0.0))
        s2 = tl.sum(tl.where(mm, B, 0.0))
        yptr = y_ptr + i
    nf = tl.cast(n, tl.float64)
    rf = tl.cast(n - 1, tl.float64)
    mu = s1 / nf
    s1f = tl.cast(s1, tl.float32)
    s2f = tl.cast(s2, tl.float32)
    nff = tl.cast(nf, tl.float32)
    rff = tl.cast(rf, tl.float32)
    mu2 = mu * mu
    a1 = tl.sum(tl.where(o < n, s1f * nff, 0.0))
    a2 = tl.sum(tl.where(o < n, s2f, 0.0))
    a3 = tl.sum(tl.where(o < n, s1f * s1f * rff, 0.0))
    a4 = tl.sum(tl.where(o < n, nff * nff * mu2, 0.0))
    a5 = tl.sum(tl.where(o < n, rff, 0.0))
    t1 = a2 - a4
    t2 = a1 * a1
    t3 = a3 - t2
    var = t3 / a5
    sv = tl.sin(tl.sqrt(tl.maximum(var, 0.0)))
    tl.store(yptr, sv.to(y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        N32 = 32
        x = x.contiguous()
        nd = x.dim()
        C = int(x.numel())
        dev = x.device
        dt = x.dtype
        dim2 = (self.dim + nd) % nd
        R = int(x.shape[dim2])
        C_out = C // R
        if nd == 1:
            y = torch.empty((1,), device=dev, dtype=dt)
            _k_std_sin[(1,)](x, y, C, R, N32, False)
            return y
        if nd == 2:
            ror = int(x.shape[0]) >= int(x.shape[1])
            if ror:
                f = x
            else:
                f = x.transpose(0, 1).contiguous()
            y = torch.empty((C_out,), device=dev, dtype=dt)
            _k_std_sin[(C_out, (C_out + N32 - 1) // N32)](f, y, R, C_out, N32, ror)
            return y
        if dim2 == 0:
            f = x.reshape(C, R)
            y = torch.empty((C_out,), device=dev, dtype=dt)
            _k_std_sin[(C_out, (C_out + N32 - 1) // N32)](f, y, R, C_out, N32, True)
            return y
        if dim2 == nd - 1:
            f = x.reshape(C_out, R)
            y = torch.empty((C_out,), device=dev, dtype=dt)
            _k_std_sin[(C_out,)](f, y, R, C_out, N32, False)
            return y
        out = [int(s) for i, s in enumerate(x.shape) if i != dim2]
        f = x.permute(*[i for i in range(nd) if i != dim2], dim2).contiguous().reshape(C_out, R)
        y = torch.empty(out, device=dev, dtype=dt)
        _k_std_sin[(C_out,)](f, y, R, C_out, N32, False)
        return y.view(out)
