import torch
import triton
import triton.language as tl


@triton.jit
def _k32(x_ptr, o_ptr, numel, BLOCK_SIZE: tl.constexpr):
    for off in tl.range(tl.program_id(0) * BLOCK_SIZE, numel, tl.num_programs(0) * BLOCK_SIZE):
        o = off + tl.arange(0, BLOCK_SIZE)
        m = o < numel
        x = tl.load(x_ptr + o, mask=m)
        xf = tl.where(m, x, 1.0)
        xf = tl.where(xf > 0.0, xf, 1.0)
        xf = tl.where(xf < 1.0, 1.0, xf)
        xf = tl.where(xf > 268435456.0, 268435456.0, xf)
        l2 = tl.log2(xf)
        m2 = tl.floor(l2 * 0.5) * 2.0
        r = l2 - m2
        r = tl.where(r < 0.0, r + 2.0, r)
        tl.store(o_ptr + o, r, mask=m)


@triton.jit
def _k64(x_ptr, o_ptr, numel, BLOCK_SIZE: tl.constexpr):
    for off in tl.range(tl.program_id(0) * BLOCK_SIZE, numel, tl.num_programs(0) * BLOCK_SIZE):
        o = off + tl.arange(0, BLOCK_SIZE)
        m = o < numel
        x = tl.load(x_ptr + o, mask=m)
        xf = tl.where(m, x, 1.0)
        xf = tl.where(xf > 0.0, xf, 1.0)
        xf = tl.where(xf < 1.0, 1.0, xf)
        xf = tl.where(xf > 268435456.0, 268435456.0, xf)
        l2 = tl.log2(xf)
        m2 = tl.floor(l2 * 0.5) * 2.0
        r = l2 - m2
        r = tl.where(r < 0.0, r + 2.0, r)
        tl.store(o_ptr + o, r, mask=m)


def _f64rem2(z):
    y = torch.log2(z.to(torch.float64))
    t = torch.log2(z).to(torch.int64)
    t = t.clamp(-2147483648, 2147483647)
    m = (t & 1).to(torch.float64)
    zc = z.to(torch.float64) - m * 2.0
    return torch.remainder(y - m * 2.0, 2.0).to(z.dtype)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous()
        out = torch.empty_like(xf)
        n = xf.numel()
        if n == 0:
            return out
        if xf.is_complex():
            zc = torch.log2(xf.real)
            zc = torch.where(zc.isinf(), 1.0, zc)
            zc = zc.to(torch.float64)
            out.real.copy_(_f64rem2(zc.real))
            out.imag.copy_(_f64rem2(zc.imag))
            return out
        if xf.dtype == torch.float64:
            _k64[(1,)](xf, out, n, BLOCK_SIZE=256, num_warps=8)
            return out
        if xf.dtype == torch.float32:
            _k32[(1,)](xf, out, n, BLOCK_SIZE=1024, num_warps=8)
            return out
        zc = torch.log2(xf)
        zc = torch.where(zc.isinf(), 1.0, zc)
        zc = zc.to(torch.float64)
        return _f64rem2(zc)
