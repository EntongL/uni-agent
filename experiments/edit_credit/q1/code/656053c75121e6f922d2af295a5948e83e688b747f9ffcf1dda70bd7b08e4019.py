import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n):
    # Compute digamma for each element, then compute prefix sum manually.
    # Since tl.cumsum doesn't support f64, we do a sequential prefix sum.
    # For small n this is fine. We process one element at a time.
    for i in range(0, n):
        # Load x[i]
        xi = tl.load(x_ptr + i)
        # Compute digamma(xi) using asymptotic expansion (valid for xi >= 1)
        inv_xi = 1.0 / xi
        inv_xi2 = inv_xi * inv_xi
        psi_xi = tl.log(xi) - 0.5 * inv_xi - (1.0 / 12.0) * inv_xi2 \
            + (1.0 / 120.0) * inv_xi2 * inv_xi2 \
            - (1.0 / 252.0) * inv_xi2 * inv_xi2 * inv_xi2 \
            + (1.0 / 240.0) * inv_xi2 * inv_xi2 * inv_xi2 * inv_xi2 \
            - (5.0 / 660.0) * inv_xi2 * inv_xi2 * inv_xi2 * inv_xi2 * inv_xi2
        # Compute prefix sum: sum of digamma(x[0..i])
        s = 0.0
        for j in range(0, i + 1):
            xj = tl.load(x_ptr + j)
            inv_xj = 1.0 / xj
            inv_xj2 = inv_xj * inv_xj
            psi_xj = tl.log(xj) - 0.5 * inv_xj - (1.0 / 12.0) * inv_xj2 \
                + (1.0 / 120.0) * inv_xj2 * inv_xj2 \
                - (1.0 / 252.0) * inv_xj2 * inv_xj2 * inv_xj2 \
                + (1.0 / 240.0) * inv_xj2 * inv_xj2 * inv_xj2 * inv_xj2 \
                - (5.0 / 660.0) * inv_xj2 * inv_xj2 * inv_xj2 * inv_xj2 * inv_xj2
            s = s + psi_xj
        tl.store(out_ptr + i, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _digamma_cumsum_kernel[(1,)](x, out, n)
        return out
