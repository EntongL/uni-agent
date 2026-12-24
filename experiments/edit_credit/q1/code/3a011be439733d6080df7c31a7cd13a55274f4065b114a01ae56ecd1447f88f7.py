import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(z):
    # Recurrence: digamma(z) = digamma(z+1) - 1/z
    # Shift z up until z >= 8, tracking how many shifts as a float.
    shifted = z
    count = tl.zeros(z.shape, dtype=tl.float32)
    while tl.min(shifted, 0) < 8.0:
        shifted = shifted + 1.0
        count = count + 1.0
    # Asymptotic expansion for digamma(s), s >= 8:
    # digamma(s) ~ ln(s) - 1/(2s) - sum_{k>=1} B_{2k} / (2k * s^{2k})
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
    # Walk back down: digamma(z) = digamma(z+n) - sum 1/(z+k)
    zcur = shifted
    for i in range(0, 16):
        zcur = zcur - 1.0
        still = (i + 1.0) <= count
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
