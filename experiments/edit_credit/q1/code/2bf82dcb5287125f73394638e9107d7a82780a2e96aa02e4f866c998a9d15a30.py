import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sq_kernel(xp, yp, sbuf, n, BLOCK_SIZE: tl.constexpr):
    """Tiled sum of squares of (x - y). Fixed grid of 256 programs; each program
    loops over tiles of the flattened vectors and atomically accumulates into sbuf[0]."""
    base = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    i = base * BLOCK_SIZE
    while i < n:
        mask = i + offs < n
        xv = tl.load(xp + i + offs, mask=mask)
        yv = tl.load(yp + i + offs, mask=mask)
        d = xv - yv
        acc += d * d
        i += nprog * BLOCK_SIZE
    tl.atomic_add(sbuf, tl.sum(acc, 0))


@triton.jit
def _sinc_kernel(sbuf, outp):
    """Single program: d = sqrt(s); result = sin(pi*d)/(pi*d) (torch.sinc, normalized)."""
    s = tl.load(sbuf)
    d = tl.sqrt(s)
    pi = 3.14159265358979323846
    th = pi * d
    c = tl.cos(th)
    sn = tl.sin(th)
    val = tl.where(th == 0.0, 1.0, sn / th)
    tl.store(outp, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()

        sbuf = torch.zeros(1, dtype=torch.float32, device=x.device)
        out = torch.empty((), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (256,)
        _dist_sq_kernel[grid](x, y, sbuf, n, BLOCK_SIZE=BLOCK_SIZE)
        _sinc_kernel[(1,)](sbuf, out)
        return out
