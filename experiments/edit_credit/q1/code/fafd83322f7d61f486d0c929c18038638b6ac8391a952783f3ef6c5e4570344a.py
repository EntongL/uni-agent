import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(z):
    # Assume z >= 1. Shift by a fixed S so shifted >= 11, use asymptotic,
    # then walk back: digamma(z) = digamma(z+S) - sum_{k=1}^{S} 1/(z+k)
    # digamma(s) = ln(s) - 1/(2s) - sum_{k>=1} B_{2k}/(2k * s^{2k})
    S = 10
    shifted = z + S
    inv = 1.0 / shifted
    inv2 = inv * inv
    # correction = 1/(2s) + 1/(12 s^2) - 1/(120 s^4) + 1/(252 s^6)
    #              - 1/(240 s^8) + 1/(132 s^10)
    corr = inv * 0.5
    corr = corr + inv2 * (1.0 / 12.0)
    inv4 = inv2 * inv2
    corr = corr - inv4 * (1.0 / 120.0)
    inv6 = inv4 * inv2
    corr = corr + inv6 * (1.0 / 252.0)
    inv8 = inv4 * inv4
    corr = corr - inv8 * (1.0 / 240.0)
    inv10 = inv8 * inv2
    corr = corr + inv10 * (1.0 / 132.0)
    val = tl.log(shifted) - corr
    # Walk back S steps: subtract 1/(z+S-1), ..., 1/(z+1)
    zcur = shifted
    for i in range(0, 10):
        zcur = zcur - 1.0
        val = val - 1.0 / zcur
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
