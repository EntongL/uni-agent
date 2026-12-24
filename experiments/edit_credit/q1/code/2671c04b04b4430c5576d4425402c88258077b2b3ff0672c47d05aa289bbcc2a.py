import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    X,
    Out,
    outer,
    reduce_dim,
    inner,
    BLOCK: tl.constexpr,
):
    # Tensor logical layout: [outer, reduce_dim, inner]
    # grid over inner (axis after the reduction axis).
    # Each program handles one `i` and loops over all `o` (outer).
    offs = tl.arange(0, BLOCK)
    mask = offs < reduce_dim
    i = tl.program_id(0)
    for o in range(0, outer):
        base = o * reduce_dim * inner + i
        x = tl.load(X + base + offs * inner, mask=mask, other=float("-inf"))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        out = x - x_max - tl.log(s)
        out = tl.abs(out)
        tl.store(Out + base + offs * inner, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        reduce_dim = 1
        rd = shape[reduce_dim]
        outer = 1
        for d in shape[:reduce_dim]:
            outer *= d
        inner = 1
        for d in shape[reduce_dim + 1:]:
            inner *= d
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(rd)
        _logsoftmax_abs_kernel[(inner,)](
            x,
            out,
            outer,
            rd,
            inner,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
