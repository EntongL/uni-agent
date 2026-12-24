import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    X,
    Out,
    rows,
    outer,
    reduce_dim,
    BLOCK: tl.constexpr,
):
    # grid: (rows, outer). Each program reduces one row of `reduce_dim`.
    r = tl.program_id(0)
    o = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < reduce_dim
    base = (o * rows + r) * reduce_dim
    x = tl.load(X + base + offs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = x - x_max - tl.log(s)
    out = tl.abs(out)
    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        reduce_dim = 1
        # outer: dims before reduce_dim; rows: dims after reduce_dim
        outer = 1
        for d in shape[:reduce_dim]:
            outer *= d
        rows = 1
        for d in shape[reduce_dim + 1:]:
            rows *= d
        rd = shape[reduce_dim]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(rd)
        _logsoftmax_abs_kernel[(rows, outer)](
            x,
            out,
            rows,
            outer,
            rd,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
