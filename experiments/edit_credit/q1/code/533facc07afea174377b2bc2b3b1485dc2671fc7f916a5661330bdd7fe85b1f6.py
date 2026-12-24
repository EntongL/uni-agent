import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    a = tl.abs(x)
    # digamma via reflection + asymptotic series
    # digamma(z) for z>0: use recurrence to shift z>=1, then series
    result = tl.zeros_like(a)
    # shift up: digamma(z) = digamma(z+m) - sum_{k=0}^{m-1} 1/(z+k)
    # handle small positive z by shifting
    z = a
    # for z < 1, digamma(z) = digamma(z+1) - 1/z
    result = tl.where(z < 1.0, tl.where(z > 0, tl.full([BLOCK], float('nan'), dtype=a.dtype), result), result)
    # Use series: digamma(z) ~ ln(z) - 1/(2z) - sum B_{2k}/(2k z^{2k}) for large z
    # Shift z up to >= 4 for convergence
    # digamma(z) = digamma(z+m) - sum_{k=0}^{m-1} 1/(z+k)
    # We'll shift until z >= 4
    # Simple approach: shift by 4 always for z in [1,4)
    # For z >= 4 use direct series
    z4 = z + 4.0
    # asymptotic series for digamma at z4 (z4 >= 5)
    inv = 1.0 / z4
    inv2 = inv * inv
    # digamma(z) ~ ln(z) - 1/(2z) - 1/(12 z^2) + 1/(120 z^4) - 1/(252 z^6) + 1/(240 z^8)
    series = tl.log(z4) - 0.5 * inv - inv2 / 12.0 + inv2 * inv2 / 120.0 - inv2 * inv2 * inv2 / 252.0 + inv2 * inv2 * inv2 * inv2 / 240.0
    # subtract the shift terms: digamma(z) = series - 1/z - 1/(z+1) - 1/(z+2) - 1/(z+3)
    # but only for z >= 1. For z in (0,1) we need extra: digamma(z) = digamma(z+1) - 1/z
    # Handle: for z >= 1: result = series - (1/z + 1/(z+1) + 1/(z+2) + 1/(z+3))
    # For 0 < z < 1: digamma(z) = digamma(z+4) - 1/z - 1/(z+1) - 1/(z+2) - 1/(z+3)
    # which is the same formula! So it works for all z > 0.
    sub = 1.0 / z + 1.0 / (z + 1.0) + 1.0 / (z + 2.0) + 1.0 / (z + 3.0)
    result = series - sub
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
