import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Compute digamma for each element, then an inclusive prefix sum.
    # This backend lacks f64 support for tl.cumsum and the reciprocal (vbrc)
    # op, so perform the math in f32 (fully supported, incl. reciprocal and
    # cumsum) and cast the result to f64 for the store.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0).to(tl.float32)
    # digamma psi(x) = psi(x+K) - sum_{j=0}^{K-1} 1/(x+j)
    # psi(y) ~ log(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4)  (asymptotic)
    K: tl.constexpr = 16
    y = x
    for k in tl.static_range(K):
        y = y + 1.0
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    psi_y = tl.log(y) - 0.5 * inv_y - 0.08333333333 * inv_y2 + 0.00833333333 * inv_y2 * inv_y2
    psi = psi_y
    for k in tl.static_range(K):
        psi = psi - 1.0 / (x + k)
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
