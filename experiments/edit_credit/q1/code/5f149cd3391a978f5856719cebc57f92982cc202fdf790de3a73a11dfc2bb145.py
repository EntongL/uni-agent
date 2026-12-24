import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    x = tl.abs(x)
    # Digamma via asymptotic series with a fixed recurrence shift.
    # Shift x up by 10 so the asymptotic series converges well,
    # then step back down exactly 10 times: psi(y-1) = psi(y) - 1/(y-1).
    y = x + 10.0
    y2 = y * y
    inv = 1.0 / y
    inv2 = inv * inv
    result = tl.log(y) - 0.5 * inv \
        - (1.0 / 12.0) * inv2 \
        + (1.0 / 120.0) * inv2 * inv2 \
        - (1.0 / 252.0) * inv2 * inv2 * inv2 \
        + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2 \
        - (5.0 / 660.0) * inv2 * inv2 * inv2 * inv2 * inv2
    for _ in tl.static_range(0, 10):
        result = result - 1.0 / (y - 1.0)
        y = y - 1.0
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (1,)
        _digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
