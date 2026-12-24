import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # compute digamma of each element then inclusive cumsum along dim 0
    # single program handles the whole (small) vector
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via series: psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{K} (-1)^k B_k / (k x^k)
    # use a robust polynomial/series approximation.
    # For x > 0, use the asymptotic expansion after shifting up to large value.
    # Simple approach: psi(x) = sum_{k=0}^{N-1} 1/(x+k) - 1/(x+N) approx for small x.
    # Use reflection-free series: psi(x) = -gamma + sum_{k=0}^{K} (1/(k+1) - 1/(x+k))
    # Euler-Mascheroni constant
    gamma = 0.57721566490153286060651209
    K: tl.constexpr = 32
    k = tl.arange(0, K)
    # psi(x) = -gamma + sum_{k=0}^{K} (1/(k+1) - 1/(x+k)) - tail
    # tail ~ 1/(2(x+K)) using asymptotic
    term = 1.0 / (k + 1.0) - 1.0 / (x[:, None] + k[None, :])
    s = tl.sum(term, axis=1)
    tail = 1.0 / (2.0 * (x + K))
    psi = -gamma + s - tail
    out = tl.cumsum(psi, axis=0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty_like(x)
        BLOCK = max(triton.next_power_of_2(n), 2)
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
