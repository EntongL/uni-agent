import torch
import triton
import triton.language as tl


@triton.jit
def _recip(z):
    # Avoid the reciprocal (vbrc) op, which this backend's verifier rejects.
    # Compute 1/z via exp(-log(z)) using only log/exp ops.
    return tl.exp(-tl.log(z))


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # digamma psi(x) then inclusive prefix sum.
    # All math in f32; only the final store casts back to f64.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0).to(tl.float32)

    # digamma via recurrence: psi(x) = psi(x+K) - sum_{j=0}^{K-1} 1/(x+j)
    # with asymptotic expansion for psi(y) at large y.
    K: tl.constexpr = 16
    y = (x + 16.0).to(tl.float32)
    inv_y = _recip(y)
    inv_y2 = inv_y * inv_y
    psi_y = tl.log(y) - 0.5 * inv_y - 0.08333333333 * inv_y2 + 0.00833333333 * inv_y2 * inv_y2
    psi = psi_y
    for k in tl.static_range(K):
        psi = psi - _recip(x + k)
    c = tl.cumsum(psi, axis=0)
    tl.store(Out + offs, c.to(tl.float64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
