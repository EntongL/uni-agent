import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_round_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.log(x + 1)
    fl = tl.floor(y)
    frac = y - fl
    up = fl + 1
    # round half to even (banker's rounding), matching torch.round
    result = tl.where(frac > 0.5, up, tl.where(frac < 0.5, fl, tl.where(fl % 2 == 0, fl, up)))
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _log1p_round_kernel[grid](x, out, n, BLOCK=block)
        return out
