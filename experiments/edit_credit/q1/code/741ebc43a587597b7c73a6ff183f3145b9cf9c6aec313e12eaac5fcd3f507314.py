import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Digamma via series expansion (Abramowitz-Stegun 6.4.5 style).
    # For small x, use recurrence to shift into a larger range.
    r = x
    acc = tl.zeros_like(r)
    # Shift up while r < 8 to improve polynomial accuracy.
    # Use a fixed number of recurrence steps guarded by comparison.
    for _ in tl.static_range(0, 8):
        m = r < 8.0
        acc = tl.where(m, acc - 1.0 / r, acc)
        r = tl.where(m, r + 1.0, r)
    # Now r >= 8. Use expansion: psi(r) = log(r) - 1/(2r)
    #   - sum_{k=1}^{K} B_{2k} / (2k * r^{2k})
    inv_r = 1.0 / r
    inv_r2 = inv_r * inv_r
    # Bernoulli-number based terms (Euler-Maclaurin):
    # psi(x) ~ log(x) - 1/(2x) - 1/(12 x^2) + 1/(120 x^4)
    #          - 1/(252 x^6) + 1/(240 x^8) - 5/(660 x^10)
    #          + 691/(32760 x^12)
    res = tl.log(r) - 0.5 * inv_r
    res = res - (1.0 / 12.0) * inv_r2
    inv_r4 = inv_r2 * inv_r2
    res = res + (1.0 / 120.0) * inv_r4
    inv_r6 = inv_r4 * inv_r2
    res = res - (1.0 / 252.0) * inv_r6
    inv_r8 = inv_r4 * inv_r4
    res = res + (1.0 / 240.0) * inv_r8
    return res + acc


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
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
