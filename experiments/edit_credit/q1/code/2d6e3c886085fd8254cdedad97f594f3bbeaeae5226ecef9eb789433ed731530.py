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
    # Shift the argument up by 11 so the smallest input (>= 1) becomes >= 12,
    # where the asymptotic (Stirling) series converges to ~1e-13, then walk
    # back with the recurrence psi(x) = psi(x+11) - sum_{j=0}^{10} 1/(x+j).
    y = x + 11.0
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    # asymptotic series: psi(y) ~ ln(y) - 1/(2y) - sum_{k=1}^{K} B_{2k}/(2k y^{2k})
    # Bernoulli numbers: B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730
    s = (1.0 / 6.0) * inv_y2
    s = s + (1.0 / 30.0) * inv_y2 * inv_y2
    s = s - (1.0 / 42.0) * inv_y2 * inv_y2 * inv_y2
    s = s + (1.0 / 30.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2
    s = s - (5.0 / 66.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    s = s + (691.0 / 2730.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    result = tl.log(y) - 0.5 * inv_y - s
    # walk back 11 steps
    result = result - 1.0 / (x + 0.0)
    result = result - 1.0 / (x + 1.0)
    result = result - 1.0 / (x + 2.0)
    result = result - 1.0 / (x + 3.0)
    result = result - 1.0 / (x + 4.0)
    result = result - 1.0 / (x + 5.0)
    result = result - 1.0 / (x + 6.0)
    result = result - 1.0 / (x + 7.0)
    result = result - 1.0 / (x + 8.0)
    result = result - 1.0 / (x + 9.0)
    result = result - 1.0 / (x + 10.0)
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
