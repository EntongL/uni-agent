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

    # per-axis repeat factors (only pick a scalar value; no data-dependent control flow)
    rbr = tl.where(DIM == 0, R, 1)
    rcr = tl.where(DIM == 1, R, 1)
    rhr = tl.where(DIM == 2, R, 1)
    rwr = tl.where(DIM == 3, R, 1)

    for start in range(pid * BLOCK, n, NPROG * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n

        b = (offs // r0).to(tl.int64)
        rem = offs - (offs // r0) * r0
        c = rem // r1
        rem = rem - c * r1
        h = rem // r2
        rem = rem - h * r2
        w = rem - h * r2

        bsrc = b // rbr
        csrc = c // rcr
        hsrc = h // rhr
        wsrc = w // rwr

        xidx = (bsrc * s0 + csrc * s1 + hsrc * s2 + wsrc * s3).to(tl.int64)

        xv = tl.load(X + xidx, mask=mask)
        yv = tl.load(Y + offs, mask=mask)
        res = tl.maximum(xv, yv)
        tl.store(OUT + offs, res, mask=mask)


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
        r0, r1, r2, r3 = out.stride()
        BLOCK = 256
        grid = (256,)
        _repmax_kernel[grid](x, y, out, R, DIM, n,
                             s0, s1, s2, s3, r0, r1, r2, r3,
                             BLOCK=BLOCK)
        return out
