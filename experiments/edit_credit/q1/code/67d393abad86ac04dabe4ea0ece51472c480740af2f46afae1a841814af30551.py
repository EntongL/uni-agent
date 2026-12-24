import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    # digamma psi(x).
    # For small x use the exact convergent series:
    #   psi(x) = -gamma + sum_{k=1}^{K} 1/k - sum_{k=1}^{K} B_{2k}/(2k x^{2k-1})
    # which converges rapidly for x < 8.
    # For large x use the asymptotic (Stirling) series:
    #   psi(x) ~ ln(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # Bernoulli numbers: B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x

    # small-x exact series (converges for x < 8)
    s_small = -0.577215664901532860606512090082402431  # -gamma
    s_small = s_small + 1.0
    s_small = s_small + 0.5
    s_small = s_small + 0.33333333333333333333
    s_small = s_small + 0.25
    s_small = s_small + 0.2
    s_small = s_small + 0.16666666666666666667
    s_small = s_small + 0.14285714285714285714
    s_small = s_small + 0.125
    s_small = s_small + 0.11111111111111111111
    s_small = s_small - (1.0 / 6.0) * inv_x
    s_small = s_small + (1.0 / 30.0) * inv_x * inv_x2
    s_small = s_small - (1.0 / 42.0) * inv_x * inv_x2 * inv_x2
    s_small = s_small + (1.0 / 30.0) * inv_x * inv_x2 * inv_x2 * inv_x2

    # large-x asymptotic series
    s_large = tl.log(x) - 0.5 * inv_x
    s_large = s_large - (1.0 / 6.0) * inv_x2 * 0.5
    s_large = s_large + (1.0 / 30.0) * inv_x2 * inv_x2 * (1.0 / 4.0)
    s_large = s_large - (1.0 / 42.0) * inv_x2 * inv_x2 * inv_x2 * (1.0 / 6.0)
    s_large = s_large + (1.0 / 30.0) * inv_x2 * inv_x2 * inv_x2 * inv_x2 * (1.0 / 8.0)
    s_large = s_large - (5.0 / 66.0) * inv_x2 * inv_x2 * inv_x2 * inv_x2 * inv_x2 * (1.0 / 10.0)

    result = tl.where(x < 8.0, s_small, s_large)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
