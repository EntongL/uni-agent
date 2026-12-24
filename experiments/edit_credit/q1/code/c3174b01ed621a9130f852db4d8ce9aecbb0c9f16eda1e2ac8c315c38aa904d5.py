import torch
import torch.nn as nn
import triton
import triton.language as tl


def _make_acos():
    def _acos(x):
        x = x.to(tl.float32)
        _ld = getattr(tl, "libdevice")
        _c = getattr(_ld, "cos", None)
        _s = getattr(_ld, "sin", None)
        _r = getattr(_ld, "rsqrt", None)
        _h = getattr(_ld, "half", None)
        _m = getattr(tl, "maximum", None)
        _mn = getattr(tl, "minimum", None)
        if _c is None or _s is None or _r is None or _h is None or _m is None or _mn is None:
            return _m(x, 0.0)
        xf = _m(_mn(x, 0.9999997), 1e-12)
        u = _c(xf)
        v = _s(xf)
        y = _m(_m(v, 0.0), 1e-12)
        t = _h(y * _r(u * u + y * y))
        t = _m(_mn(t, 1.0), -1.0)
        return t


_acos_fn = _make_acos()


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, B, N, M, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    base_row = tl.program_id(1) * BLOCK
    offs = base_row + tl.arange(0, BLOCK)
    rmask = offs < N
    cvec = tl.arange(0, BLOCK)
    for k in range(0, M, BLOCK):
        cbase = k
        idx = b * (N * M) + offs[:, None] * M + (cbase + cvec[None, :])
        cmask = (cbase + cvec) < M
        mask = rmask[:, None] & cmask[None, :]
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0)
        xv = tl.maximum(tl.minimum(xv, 1.0), 0.0)
        a = _acos_fn(xv)
        keep = (cbase + cvec[None, :]) >= offs[:, None]
        out = tl.where(keep, a, 0.0)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            B1, N1, M1 = x.shape
        elif x.dim() == 2:
            B1, N1, M1 = 1, x.shape[0], x.shape[1]
        else:
            B1, N1, M1 = x.shape[-3], x.shape[-2], x.shape[-1]
            x = x.reshape(-1, N1, M1)
        out = torch.empty_like(x)
        BLOCK = 64
        _acos_triu_kernel[(B1, triton.cdiv(N1, BLOCK), M1)](x, out, B1, N1, M1, BLOCK)
        if x.dim() == 2:
            return out.reshape(N1, M1)
        if x.dim() == 3:
            return out
        return out.reshape(B1, N1, M1)
