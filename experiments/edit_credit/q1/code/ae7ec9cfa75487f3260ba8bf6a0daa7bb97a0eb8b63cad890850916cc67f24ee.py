import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Y,
                              R, N0,
                              N1, N2, N3,
                              NDIM,
                              BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    off = base + tl.arange(0, BLOCK_SIZE)
    total = N0 * N1 * N2 * N3
    inb = off < total
    if NDIM == 4:
        f0 = off // (N1 * N2 * N3)
        f1 = (off % (N1 * N2 * N3)) // (N2 * N3)
        f2 = (off % (N2 * N3)) // N3
        f3 = off % N3
        src = ((f0 // R) * N1 + f1) * (N2 * N3) + f2 * N3 + f3
        vals = tl.load(X + src, mask=inb)
    elif NDIM == 3:
        f0 = off // (N1 * N2)
        f1 = (off % (N1 * N2)) // N2
        f2 = off % N2
        src = (f0 // R) * (N1 * N2) + f1 * N2 + f2
        vals = tl.load(X + src, mask=inb)
    elif NDIM == 2:
        f0 = off // N1
        f1 = off % N1
        src = (f0 // R) * N1 + f1
        vals = tl.load(X + src, mask=inb)
    else:
        f0 = off
        src = f0 // R
        vals = tl.load(X + src, mask=inb)
    tl.store(Y + off, vals, mask=inb)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        rt = self.repeat_times
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        s = [1, 1, 1, 1]
        for i in range(ndim):
            s[i] = shape[i]
        n0 = s[0]
        y = torch.empty((n0 * rt, *shape[1:]), dtype=x.dtype, device=x.device)
        total = y.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](x, y, rt, n0,
                                        s[1], s[2], s[3], ndim,
                                        BLOCK_SIZE=BLOCK_SIZE)
        return y
