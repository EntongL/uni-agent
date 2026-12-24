import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(xp, yp, outp, n, BLOCK: tl.constexpr):
    """Single fused kernel computing torch.sinc(torch.dist(x, y)).

    One program loads the flattened (row-major) x and y vectors, computes
    s = sum((x - y)^2), d = sqrt(s)  (the L2 distance), and stores the
    normalized sinc  sin(pi*d)/(pi*d)  into the scalar output.
    """
    offs = tl.arange(0, BLOCK)
    m = offs < n
    xv = tl.load(xp + offs, mask=m)
    yv = tl.load(yp + offs, mask=m)
    d = xv - yv
    s = tl.sum(d * d)
    dist = tl.sqrt(s)
    pi = 3.14159265358979323846
    th = pi * dist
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

        out = torch.empty((), dtype=torch.float32, device=x.device)
        _dist_sinc_kernel[(1,)](x, y, out, n, BLOCK=8192)
        return out
