import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, Out, TOTAL, TILE: tl.constexpr):
    # single program computes sum of squared diffs over TOTAL elements
    acc = tl.zeros((1,), dtype=tl.float32)
    for base in range(0, TOTAL, TILE):
        offs = base + tl.arange(0, TILE)
        mask = offs < TOTAL
        xv = tl.load(X + offs, mask=mask, other=0.0)
        yv = tl.load(Y + offs, mask=mask, other=0.0)
        d = xv - yv
        acc += tl.sum(d * d)
    dist = tl.sqrt(acc)
    # sinc(t) = sin(pi * t) / (pi * t); sinc(0)=1
    pt = 3.14159265358979323846 * dist
    out_val = tl.sin(pt) / tl.where(pt == 0, 1.0, pt)
    tl.store(Out, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        total = x.numel()
        grid = (1,)
        TILE = 8192
        _dist_sinc_kernel[grid](x, y, out, total, TILE=TILE, num_warps=8)
        return out
