import torch
import triton
import triton.language as tl


@triton.jit
def _dist_partial_kernel(xp, yp, outp, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(xp + offs, mask=mask)
    yv = tl.load(yp + offs, mask=mask)
    d = xv - yv
    s = tl.sum(d * d)
    tl.atomic_add(outp, s)


@triton.jit
def _sinc_kernel(distp, outp):
    s = tl.load(distp)
    dist = tl.sqrt(s)
    px = 3.14159265358979323846264338327950288419716939937510582097494459230 * dist
    # sinc(dist) = sin(pi*dist) / (pi*dist), limit 1 at dist == 0
    val = tl.sin(px) / px
    val = tl.where(dist == 0, 1.0, val)
    tl.store(outp, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        dev = x.device

        dist_sq = torch.zeros((), device=dev, dtype=torch.float32)
        result = torch.empty((), device=dev, dtype=torch.float32)

        BLOCK_SIZE = 1024
        nprog = triton.cdiv(N, BLOCK_SIZE)
        if nprog > 65535:
            nprog = 65535
        _dist_partial_kernel[(nprog,)](x, y, dist_sq, N, BLOCK_SIZE=BLOCK_SIZE)
        _sinc_kernel[(1,)](dist_sq, result)

        return result
