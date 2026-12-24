import torch
import triton
import triton.language as tl


@triton.jit
def _round_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # round-to-nearest-integer (banker's tie handling), then clamp negatives to 0
    frac = x - tl.math.floor(x)
    two_frac = frac + frac
    # even integer -> keep floor; even fraction -> ceil; odd integer -> floor
    even_int = (two_frac + two_frac) == (x + x)
    even_frac = (two_frac + two_frac) == (two_frac + two_frac)
    r = tl.where(even_frac, tl.math.ceil(x), tl.math.floor(x))
    r = tl.where(even_int, tl.math.floor(x), r)
    y = tl.where(r < 0, 0.0, r)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _round_clamp_kernel[grid](x, out, n, BLOCK=1024)
        return out
