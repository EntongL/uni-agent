import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(z):
    # Assume z >= 1. Shift by a fixed S so shifted >= 11, use asymptotic,
    # then walk back: digamma(z) = digamma(z+S) - sum_{k=1}^{S} 1/(z+k)
    S = 10
    shifted = z + S
    inv = 1.0 / shifted
    inv2 = inv * inv
    s = inv2
    term = (1.0 / 2.0) * s
    s = s * inv2
    term = term - (1.0 / 6.0) * s
    s = s * inv2
    term = term + (1.0 / 12.0) * s
    s = s * inv2
    term = term - (1.0 / 30.0) * s
    s = s * inv2
    term = term + (1.0 / 42.0) * s
    s = s * inv2
    term = term - (1.0 / 30.0) * s
    val = tl.log(shifted) - term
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
