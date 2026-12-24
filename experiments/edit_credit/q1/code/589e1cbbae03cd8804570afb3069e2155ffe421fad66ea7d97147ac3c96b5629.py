import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dbg_kernel(X, Y, DBG,
                R, DIM,
                s0, s1, s2, s3,
                r0, r1, r2, r3,
                S0, S1, S2, S3, S4, S5, S6, S7):
    pid = tl.program_id(0)
    rbr = tl.where(DIM == 0, R, 1)
    rcr = tl.where(DIM == 1, R, 1)
    rhr = tl.where(DIM == 2, R, 1)
    rwr = tl.where(DIM == 3, R, 1)
    for j in range(0, 8):
        off = pid * 8 + j
        b = off // r0
        rem = off - b * r0
        c = rem // r1
        rem = rem - c * r1
        h = rem // r2
        rem = rem - h * r2
        w = rem - h * r2
        bsrc = b // rbr
        csrc = c // rcr
        hsrc = h // rhr
        wsrc = w // rwr
        xoff = bsrc * s0 + csrc * s1 + hsrc * s2 + wsrc * s3
        gv = tl.load(X + xoff)
        xv = tl.load(X + (S0 + j * s0))
        yv = tl.load(Y + (S1 + j * r0))
        tl.store(DBG + (j * 8 + 0), gv)
        tl.store(DBG + (j * 8 + 1), xv)
        tl.store(DBG + (j * 8 + 2), yv)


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
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        b = offs // r0
        rem = offs - b * r0
        c = rem // r1
        rem = rem - c * r1
        h = rem // r2
        rem = rem - h * r2
        w = rem - h * r2
        bsrc = b // rbr
        csrc = c // rcr
        hsrc = h // rhr
        wsrc = w // rwr
        xoff = bsrc * s0 + csrc * s1 + hsrc * s2 + wsrc * s3
        xv = tl.load(X + xoff, mask=mask)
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
        r0, r1, r2, r3 = y.stride()

        dbg = torch.zeros(8 * 8, dtype=out.dtype, device=out.device)
        S0 = 0
        S1 = r0 * 0 + r1 * 1 + r2 * 0 + r3 * 0  # flat offset of x[0,1,0,0]
        S2 = r0 * 0 + r1 * 1 + r2 * 1 + r3 * 0
        S3 = r0 * 0 + r1 * 1 + r2 * 0 + r3 * 1
        S4 = r0 * 0 + r1 * 2 + r2 * 0 + r3 * 0
        S5 = r0 * 0 + r1 * 2 + r2 * 1 + r3 * 0
        S6 = r0 * 0 + r1 * 2 + r2 * 0 + r3 * 1
        S7 = r0 * 0 + r1 * 3 + r2 * 0 + r3 * 0
        _dbg_kernel[(1,)](x, y, dbg, R, DIM, s0, s1, s2, s3, r0, r1, r2, r3,
                          S0, S1, S2, S3, S4, S5, S6, S7)

        BLOCK = 256
        grid = (256,)
        _repmax_kernel[grid](x, y, out, R, DIM, n,
                             s0, s1, s2, s3, r0, r1, r2, r3,
                             BLOCK=BLOCK)
        return out
