import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(xp, yp, outp, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(xp + offs, mask=mask)
    yv = tl.load(yp + offs, mask=mask)
    d = xv - yv
    s = tl.sum(d * d)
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

        result = torch.empty((), device=dev, dtype=torch.float32)

        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        _dist_sinc_kernel[(1,)](x, y, result, N, BLOCK_SIZE=BLOCK_SIZE)

        return result
