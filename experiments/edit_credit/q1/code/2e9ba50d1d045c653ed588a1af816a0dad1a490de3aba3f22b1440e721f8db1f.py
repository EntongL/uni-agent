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
    # Tensor logical layout: [outer, reduce_dim, inner] where
    #   outer = prod(shape[:rdim]), inner = prod(shape[rdim+1:])
    # reduce along the middle axis (size reduce_dim).
    offs = tl.arange(0, BLOCK)
    mask = offs < reduce_dim
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = outer * inner
    while pid < total:
        o = pid // inner
        i = pid % inner
        # element (o, r, i) is at ((o * reduce_dim + r) * inner + i)
        base = o * reduce_dim * inner + i
        x = tl.load(X + base + offs * inner, mask=mask, other=float("-inf"))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        out = x - x_max - tl.log(s)
        out = tl.abs(out)
        tl.store(Out + base + offs * inner, out, mask=mask)
        pid += nprog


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
        _logsoftmax_abs_kernel[(256,)](
            x,
            out,
            outer,
            rd,
            inner,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
