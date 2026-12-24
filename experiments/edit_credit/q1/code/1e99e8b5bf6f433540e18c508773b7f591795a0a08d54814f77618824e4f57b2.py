import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # digamma via series: psi(x) = log(x) - 1/(2x) - sum_{k=1} 1/(x+k) approx
    # Use the standard asymptotic / series identity:
    # psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{K} 1/(x+k) + correction
    # For accuracy use: psi(x) = psi(x+K) - sum_{k=0}^{K-1} 1/(x+k)
    # and psi(y) ~ ln(y) - 1/(2y) - 1/(12 y^2) for large y.
    # Shift up by K so argument is large.
    K: tl.constexpr = 8
    y = x
    for k in tl.static_range(K):
        y = y + 1.0
    # psi(y) approximation (asymptotic)
    psi_y = tl.log(y) - 1.0 / (2.0 * y) - 1.0 / (12.0 * y * y) + 1.0 / (120.0 * y * y * y * y)
    # walk back down: psi(x) = psi(y) - sum_{j=0}^{K-1} 1/(x + j)
    psi = psi_y
    for k in tl.static_range(K):
        psi = psi - 1.0 / (x + k)
    # cumsum along dim 0
    c = tl.cumsum(psi, axis=0)
    tl.store(Out + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
