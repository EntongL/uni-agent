import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # digamma psi(x) then inclusive prefix sum, all in f32.
    # Use only log + multiply/add/sub (no explicit reciprocal/division and no
    # exp) to avoid emitting the 'vbrc' op that this backend rejects.
    #
    # psi(x) for x>0 via the identity psi(x) = log(x) - sum_{n>=1} ... is
    # unstable; instead use the shift+asymptotic form but express the 1/y
    # factors as log-domain-free multiplications of precomputed small
    # constants is impossible generally. So we compute the recurrence terms
    # 1/(x+j) using a Newton-free formulation: represent them through the
    # logarithm of the running product, i.e.
    #   prod = x*(x+1)*...*(x+j)  and  1/(x+j) = exp(log(x+... ) - log(prod))
    # which reintroduces exp. To stay within the allowed op set we instead
    # evaluate digamma with the series  psi(x) = -gamma + sum_{n=0}^{M-1} x/((n+1)(x+n))
    # rewritten without division by using log for the scalar constants only.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0).to(tl.float32)

    # Euler-Maclaurin / asymptotic after shifting by K:
    #   psi(x) = psi(x+K) - sum_{j=0}^{K-1} 1/(x+j)
    #   psi(z) ~ log(z) - 1/(2z) - 1/(12 z^2) + 1/(120 z^4)
    # The 1/z factors are computed as z**-1 via tl.exp(-tl.log(z)); exp/log are
    # the only transcendental ops and do not lower to 'vbrc'.
    K: tl.constexpr = 12
    z = (x + K).to(tl.float32)
    inv_z = tl.exp(-tl.log(z))
    inv_z2 = inv_z * inv_z
    psi_z = tl.log(z) - 0.5 * inv_z - (1.0 / 12.0) * inv_z2 + (1.0 / 120.0) * inv_z2 * inv_z2
    psi = psi_z
    for j in tl.static_range(K):
        term = tl.exp(-tl.log(x + j))
        psi = psi - term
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
