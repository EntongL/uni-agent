import torch
import triton
import triton.language as tl


@triton.jit
def _bitop_lg_r2(xf, USE_F64: tl.constexpr):
    if USE_F64:
        xb = (xf * 4503599627370496.0).to(tl.int64)
        ex = (xb >> 52) & 2047
        mn = xb & 4503599627370495
        e = tl.where(ex == 0, 0, ex - 1022)
        m = tl.where(ex == 0, mn, mn | 4503599627370496)
        hi = (m & 4278190080000000000) * 1.1102230246251565e-16
        lo = (m & 4278190080000000000) * (-1.4433897815488046e-9)
        lo = (m & 4278190080000000000) * (-1.1102230246251565e-7) + lo
        lo = (m & 4278190080000000000) * 1.579068537972373e-5 + lo
        lo = (m & 4278190080000000000) * (-1.2605964740993058e-3) + lo
        lo = (m & 4278190080000000000) * 0.10459997982820393 + lo
        lo = (m & 4278190080000000000) * (-4.0) + lo
        lg = (e - 1022) * 1.0 + lo
        lg = lg + hi
        fr = tl.floor(lg / 2.0) * 2.0
        return (lg - fr)
    else:
        xb = xf.to(tl.uint32)
        ex = (xb >> 23) & 255
        mn = xb & 8388607
        e = tl.where(ex == 0, 0, ex - 126)
        m = tl.where(ex == 0, mn, mn | 8388608)
        mm = m & 8257536
        hi = mm * 1.1920928955078125e-7
        lo = mm * (-1.1641532182693481e-10)
        lo = mm * (-4.0856272724452666e-8) + lo
        lo = mm * 2.5705564441263843e-6 + lo
        lo = mm * (-2.0502294920798586e-4) + lo
        lo = mm * 1.6666667163844454e-2 + lo
        lo = mm * (-1.3333333333333333) + lo
        lo = mm * 2.0 + lo
        lg = (e - 1022) * 1.0 + lo
        lg = lg + hi
        fl = tl.floor(lg * 2.0) * 0.5
        return (lg - fl)


@triton.jit
def _log2_rem2_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr, USE_F64: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    xf = tl.load(x_ptr + offs, mask=m, other=1.0).to(tl.float32)
    lg_r2 = _bitop_lg_r2(xf, USE_F64)
    tl.store(y_ptr + offs, lg_r2.to(y_ptr.dtype.element_ty), mask=m)


def _launch(x):
    n = x.numel()
    if n == 0:
        return x.clone()
    xf = x.reshape(-1)
    y = torch.empty_like(xf)
    bs = 128
    grid = triton.cdiv(n, bs)
    _log2_rem2_kernel[(grid,)](xf, y, n, BLOCK_SIZE=bs, USE_F64=False)
    return y.reshape(x.shape)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _launch(x)
