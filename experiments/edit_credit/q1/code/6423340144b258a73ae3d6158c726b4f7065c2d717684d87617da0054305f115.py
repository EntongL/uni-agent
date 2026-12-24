import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ne_where_clamp_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    threshold,
    total,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        xv = tl.load(x_ptr + n, mask=mask, other=0.0)
        yv = tl.load(y_ptr + n, mask=mask, other=0.0)
        cond = xv != yv
        res = tl.where(cond, xv, yv)
        res = tl.where(res < threshold, res, threshold)
        tl.store(out_ptr + n, res, mask=mask)


def _ne_where_clamp(x, y, threshold):
    out = torch.empty_like(x)
    total = x.numel()
    BLOCK = 1024
    grid = (256,)
    _ne_where_clamp_kernel[grid](
        x, y, out, threshold, total, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _ne_where_clamp(x, y, self.threshold)
