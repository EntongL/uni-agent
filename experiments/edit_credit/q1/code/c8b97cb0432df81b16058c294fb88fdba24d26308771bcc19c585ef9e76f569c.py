import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(z):
    # Reflection: digamma(z) = digamma(1-z) + pi / sin(pi*z)
    # For z in (0,1). We handle z>=1 via recurrence to push into [1,2).
    # Use asymptotic expansion for large argument.
    result = tl.zeros_like(z, dtype=tl.float32)
    # Recurrence: digamma(z) = digamma(z+1) - 1/z
    # Shift z up until z >= 8, then use asymptotic series.
    shifted = z
    count = tl.zeros_like(z, dtype=tl.int32)
    while tl.min(shifted, 0) < 8.0:
        shifted = shifted + 1.0
        count = count + 1
    # Asymptotic: digamma(s) ~ ln(s) - 1/(2s) - sum B_{2k}/(2k s^{2k})
    inv = 1.0 / shifted
    inv2 = inv * inv
    # Bernoulli-based correction terms
    series = (inv2 * (inv2 * (inv2 * (inv2 * (inv2 * (inv2 * (
        inv2 * (inv2 * (inv2 * (inv2 * (inv2 * (
            1.0 / 42.0) * inv2 - 1.0 / 30.0) + 1.0 / 12.0)
        - 1.0 / 6.0) + 1.0 / 2.0) - 1.0 / 6.0)
    + 1.0 / 12.0) - 1.0 / 30.0) + 1.0 / 42.0))
    val = tl.log(shifted) - 0.5 * inv - series
    # Walk back: digamma(z) = digamma(z+n) - sum_{k=0}^{n-1} 1/(z+k)
    # Reconstruct by stepping down.
    # We shifted by 'count' amounts, so undo.
    # Since count is uniform per element, loop.
    zcur = shifted
    for i in range(0, 16):
        zcur = zcur - 1.0
        still = (i + 1) <= count
        val = tl.where(still, val - 1.0 / zcur, val)
    return val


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
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=block)
        return out
