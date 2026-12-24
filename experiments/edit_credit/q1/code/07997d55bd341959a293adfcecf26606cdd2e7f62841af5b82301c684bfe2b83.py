import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_round_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.log(1.0 + x)
    # round to nearest even (banker's rounding), matching torch.round
    fl = tl.floor(y)
    frac = y - fl
    r = tl.where(frac > 0.5, fl + 1.0,
                 tl.where(frac < 0.5, fl,
                          tl.where(tl.fmod(fl, 2.0) == 0.0, fl, fl + 1.0)))
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        if N == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log1p_round_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
