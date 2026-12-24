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
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n

    # y linear index -> (b, c, h, w)
    b = offs // r0
    rem = offs - b * r0
    c = rem // r1
    rem = rem - c * r1
    h = rem // r2
    rem = rem - h * r2
    w = rem - h * r2

    yv = tl.load(Y + offs, mask=mask)

    if DIM == 0:
        xr = b // R
        bsrc = xr
        xidx = bsrc * s0 + c * s1 + h * s2 + w * s3
    elif DIM == 1:
        xr = c // R
        csrc = xr
        xidx = b * s0 + csrc * s1 + h * s2 + w * s3
    elif DIM == 2:
        xr = h // R
        hsrc = xr
        xidx = b * s0 + c * s1 + hsrc * s2 + w * s3
    else:
        xr = w // R
        wsrc = xr
        xidx = b * s0 + c * s1 + h * s2 + wsrc * s3

    xv = tl.load(X + xidx, mask=mask)
    res = tl.maximum(xv, yv)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        out = torch.empty_like(y)
        B, C, H, W = y.shape
        R = self.repeat_times
        DIM = self.dim
        n = out.numel()
        s0, s1, s2, s3 = x.stride()
        r0, r1, r2, r3 = out.stride()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _repmax_kernel[grid](x, y, out, R, DIM, n,
                             s0, s1, s2, s3, r0, r1, r2, r3,
                             BLOCK=BLOCK)
        return out
