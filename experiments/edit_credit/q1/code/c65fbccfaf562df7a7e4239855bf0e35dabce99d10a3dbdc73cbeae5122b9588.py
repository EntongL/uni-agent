import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # psi(x) for x > 0.  Use asymptotic expansion for large x, and the
    # recurrence psi(x) = psi(x+1) - 1/x to shift small x up to the region
    # where the asymptotic series is accurate.
    big = x > 8.0
    y = tl.where(big, x, x + 8.0)
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    # psi(y) ~ log(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4) - 1/(252 y^6)
    psi_y = (
        tl.log(y)
        - 0.5 * inv_y
        - inv_y2 / 12.0
        + (inv_y2 * inv_y2) / 120.0
        - (inv_y2 * inv_y2 * inv_y2) / 252.0
    )
    if big:
        return psi_y
    # Shift back down: psi(x) = psi(x+8) - sum_{i=0}^{7} 1/(x+i)
    idx = tl.arange(0, 8)
    corr = 1.0 / (x + idx.to(tl.float32))
    return psi_y - tl.sum(corr, axis=0)


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    y = _digamma(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
