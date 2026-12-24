import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repmax_kernel(X, Y, OUT,
                   R, DIM,
                   n,
                   s0, s1, s2, s3,
                   r0, r1, r2, r3,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    rbr = tl.where(DIM == 0, R, 1)
    rcr = tl.where(DIM == 1, R, 1)
    rhr = tl.where(DIM == 2, R, 1)
    rwr = tl.where(DIM == 3, R, 1)
    for start in range(pid * BLOCK, n, NPROG * BLOCK):
        # x-gather idiom: base pointer + single integer offset (no affine product-sum).
        # y-idempotent idiom: base pointer + contiguous arange offset.
        xoff = start + tl.arange(0, BLOCK)
        yoff = start + tl.arange(0, BLOCK)
        mask = xoff < n
        b = xoff // r0
        rem = xoff - b * r0
        c = rem // r1
        rem = rem - c * r1
        h = rem // r2
        rem = rem - h * r2
        w = rem - h * r2
        bsrc = b // rbr
        csrc = c // rcr
        hsrc = h // rhr
        wsrc = w // rwr
        # Single combined x element offset (computed per-element, not a product-sum of scalars).
        xo = bsrc * s0 + csrc * s1 + hsrc * s2 + wsrc * s3
        xv = tl.load(X + xo, mask=mask)
        yv = tl.load(Y + yoff, mask=mask)
        res = tl.maximum(xv, yv)
        tl.store(OUT + yoff, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        out = torch.empty_like(y)
        R = self.repeat_times
        DIM = self.dim
        n = out.numel()
        s0, s1, s2, s3 = x.stride()
        r0, r1, r2, r3 = y.stride()
        BLOCK = 256
        grid = (256,)
        _repmax_kernel[grid](x, y, out, R, DIM, n,
                             s0, s1, s2, s3, r0, r1, r2, r3,
                             BLOCK=BLOCK)
        return out
