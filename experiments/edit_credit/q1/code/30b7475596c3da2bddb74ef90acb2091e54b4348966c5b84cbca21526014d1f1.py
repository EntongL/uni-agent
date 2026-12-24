import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_kernel(x, y, out, batch, width, height, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = width * height
    row = pid
    if row >= rows:
        return
    b = row // height
    h = row % height
    offs = tl.arange(0, BLOCK)
    mask = offs < width
    base = (b * width + h) * height
    xv = tl.load(x + base + offs, mask=mask, other=float('-inf'))
    yv = tl.load(y + base + offs, mask=mask, other=float('-inf'))
    xm = tl.max(xv, axis=0)
    logsumexp = xm + tl.log(tl.exp(xv - xm).sum(axis=0))
    xs = xv - logsumexp
    ym = tl.max(yv, axis=0)
    logsumexpy = ym + tl.log(tl.exp(yv - ym).sum(axis=0))
    ys = yv - logsumexpy
    res = (xs == ys).to(out.dtype.element_ty)
    tl.store(out + base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, width, height = x.shape
        rows = width * height
        grid = (rows,)
        _logsoftmax_kernel[grid](x, y, out, batch, width, height, BLOCK=256)
        return out
