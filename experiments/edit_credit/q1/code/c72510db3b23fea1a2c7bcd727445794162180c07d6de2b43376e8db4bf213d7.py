import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N):
    # Compute digamma for each element, then an inclusive prefix sum.
    # This backend lacks f64 support for tl.cumsum and the reciprocal (vbrc)
    # op (including f64 constant folds like 1.0/12.0), so:
    #   - use precomputed float literals instead of f64 constant division
    #   - form reciprocals as exp(-log(v)) to avoid the f64 reciprocal op
    #   - do a manual sequential prefix sum instead of tl.cumsum
    # Use [1]-shaped fp64 blocks throughout for type consistency.
    total = tl.full([1], 0.0, dtype=tl.float64)
    for i in range(0, N):
        ib = tl.full([1], i, dtype=tl.int32)
        x = tl.load(X + ib).to(tl.float64)
        # digamma psi(x) = psi(x+K) - sum_{j=0}^{K-1} 1/(x+j)
        # psi(y) ~ log(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4)  (asymptotic)
        K: tl.constexpr = 16
        y = x
        for k in tl.static_range(K):
            y = y + 1.0
        inv_y = tl.exp(-tl.log(y))
        inv_y2 = inv_y * inv_y
        psi_y = tl.log(y) - 0.5 * inv_y - 0.08333333333333333 * inv_y2 + 0.008333333333333333 * inv_y2 * inv_y2
        psi = psi_y
        for k in tl.static_range(K):
            psi = psi - tl.exp(-tl.log(x + k))
        total = total + psi
        tl.store(Out + ib, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _digamma_cumsum_kernel[(1,)](x, out, n)
        return out
