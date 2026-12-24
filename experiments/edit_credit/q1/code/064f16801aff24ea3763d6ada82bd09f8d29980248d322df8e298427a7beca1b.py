import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem2_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xf = tl.load(x_ptr + offs, mask=mask, other=0.0)
    l2 = tl.log2(xf)
    l2 = tl.where(l2 >= 0.0, l2, 0.0)
    k32 = tl.floor(l2).to(tl.int32)
    k2i = k32 & 0x3FF
    k2i = k2i + (0x380 - 0x380 * (k2i >> 9))
    e1 = (k2i >> 1) + 0x3F80
    e2 = (k2i & 1) + 0x3F80
    c1 = tl.full((), 1.0, dtype=xf.dtype).bitcast(tl.uint32)
    c2 = tl.full((), 1.0, dtype=xf.dtype).bitcast(tl.uint32)
    p1 = c1 << (e1 << 22)
    p2 = c1 << (e2 << 12)
    p1 = p1.bitcast(xf.dtype)
    p2 = p2.bitcast(xf.dtype)
    pow2k = p1 * p2
    rem = xf - pow2k * 2.0
    out = tl.where(rem >= 0.0, rem, rem + 2.0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        if n > 0:
            _log2_rem2_kernel[(1,)](x, out, n, BLOCK_SIZE=1024, num_warps=16)
        return out
