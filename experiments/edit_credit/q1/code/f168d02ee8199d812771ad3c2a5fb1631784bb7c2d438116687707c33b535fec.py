import torch
import triton
import triton.language as tl


@triton.jit
def _round_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.round is round-half-to-even (banker's rounding)
    fl = tl.floor(x)
    frac = x - fl
    # tie (frac == 0.5): round to even; else standard round
    rounded = tl.where(
        frac == 0.5,
        tl.where(fl % 2 == 0, fl, fl + 1),
        tl.floor(x + 0.5),
    )
    result = tl.where(rounded < 0, tl.zeros((), dtype=x.dtype), rounded)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _round_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
