import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repmax_kernel(X, Y, OUT,
                   R, DIM,
                   n,
                   c0, c1, c2, c3,
                   r0, r1, r2, r3,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)

    yv = tl.zeros((BLOCK,), dtype=Y.dtype.element_ty)
    xr = tl.zeros((BLOCK,), dtype=tl.int32)
    offs = tl.zeros((BLOCK,), dtype=tl.int32)
    mask = tl.zeros((BLOCK,), dtype=tl.int1)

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

        if DIM == 0:
            xr = b // R
            xidx = (xr * c0 + c * c1 + h * c2 + w * c3).to(tl.int64)
        elif DIM == 1:
            xr = c // R
            xidx = (b * c0 + xr * c1 + h * c2 + w * c3).to(tl.int64)
        elif DIM == 2:
            xr = h // R
            xidx = (b * c0 + c * c1 + xr * c2 + w * c3).to(tl.int64)
        else:
            xr = w // R
            xidx = (b * c0 + c * c1 + h * c2 + xr * c3).to(tl.int64)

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
        c0, c1, c2, c3 = x.stride()
        r0, r1, r2, r3 = out.stride()
        BLOCK = 256
        grid = (256,)
        _repmax_kernel[grid](x, y, out, R, DIM, n,
                             c0, c1, c2, c3, r0, r1, r2, r3,
                             BLOCK=BLOCK)
        return out
