import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    X,
    Out,
    rows,
    reduce_dim,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < reduce_dim
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    while pid < rows:
        base = pid * reduce_dim
        x = tl.load(X + base + offs, mask=mask, other=float("-inf"))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        out = x - x_max - tl.log(s)
        out = tl.abs(out)
        tl.store(Out + base + offs, out, mask=mask)
        pid += nprog


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        reduce_dim = 1
        rd = shape[reduce_dim]
        rows = x.numel() // rd
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(rd)
        _logsoftmax_abs_kernel[(256,)](
            x,
            out,
            rows,
            rd,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
