import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Digamma via asymptotic expansion for large x and recurrence reduction.
    # psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k} / (2k * x^{2k})  (large x)
    # For general positive x, shift up to a large value then subtract the
    # accumulated 1/(x - i) terms.
    K: tl.constexpr = 12
    i = tl.arange(0, K)
    # Shift x up by K so the asymptotic series is accurate.
    y = x + K
    # Asymptotic series in 1/y.
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    # Bernoulli-number based coefficients: psi(y) ~ log(y) - 1/(2y)
    #   - sum_{k=1} B_{2k}/(2k y^{2k})
    term = tl.full([K], 0.0, dtype=tl.float32)
    term = term - inv_y2  # B2/2 = 1/6 -> -1/(6 y^2); use generic 1/y^2 * coeff
    # Use a simpler, robust formulation: recurrence from y down to x.
    # psi(x) = psi(y) - sum_{i=0}^{K-1} 1/(x + i)
    # psi(y) approximated by log(y) - 1/(2y)
    psi_y = tl.log(y) - 0.5 / y
    # subtract harmonic-like terms
    idx = tl.arange(0, K)
    denom = x + idx.to(tl.float32)
    corr = tl.sum(1.0 / denom, axis=0)
    return psi_y - corr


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
