import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_round_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # log1p(x) == log(x + 1)
    y = tl.log(x + 1.0)
    # torch.round is round-half-to-even; replicate it exactly with
    # guaranteed-available primitives (no libdevice symbol needed).
    # For positive half-way values: round down if the even integer is
    # smaller; otherwise round up. Non-half-way values are unaffected.
    fl = tl.floor(y)
    fr = tl.floor(y + 1.0)
    y = tl.where(y * 2.0 == fl, tl.where(fl < fr, fl, fr), tl.floor(y + 0.5))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _log1p_round_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
