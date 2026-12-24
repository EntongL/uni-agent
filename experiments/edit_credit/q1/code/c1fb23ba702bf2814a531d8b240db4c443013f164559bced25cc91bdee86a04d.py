import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_kernel(x, y, out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # x, y: [batch, width, height]; logsoftmax over dim=1 (width)
    batch = x.shape[0]
    width = x.shape[1]
    height = x.shape[2]
    # Each program handles one (batch, height) row of length width
    rows = width * height
    row = pid
    if row >= rows:
        return
    b = row // height
    h = row % height
    offs = tl.arange(0, BLOCK)
    mask = offs < width
    xv = tl.load(x + (b * width + h) * 1 + offs * height, mask=mask, other=float('-inf'))
    yv = tl.load(y + (b * width + h) * 1 + offs * height, mask=mask, other=float('-inf'))
    # logsoftmax along width: x - logsumexp(x)
    xm = tl.max(xv, axis=0)
    sumexp = tl.exp(xv - xm).sum(axis=0)
    logsumexp = xm + tl.log(sumexp)
    xs = xv - logsumexp
    ym = tl.max(yv, axis=0)
    sumexpy = tl.exp(yv - ym).sum(axis=0)
    logsumexpy = ym + tl.log(sumexpy)
    ys = yv - logsumexpy
    res = (xs == ys).to(out.dtype.element_ty)
    tl.store(out + (b * width + h) * 1 + offs * height, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, width, height = x.shape
        rows = width * height
        grid = (rows,)
        _logsoftmax_kernel[grid](x, y, out, x.numel(), BLOCK=256)
        return out
