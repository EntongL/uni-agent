import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # out[i] = sum_{j<=i} digamma(x[j])
    # f64 is not supported by tl.cumsum / tl.sum on this backend, so the
    # inclusive scan is done with a scalar running sum and masked scalar
    # stores.  BLOCK is small (next_power_of_2 of n).
    running = 0.0
    for i in range(0, BLOCK):
        xi = tl.load(x_ptr + i, mask=(i < n), other=1.0)

        # digamma(xi) via upward shift + asymptotic expansion.
        # psi(x+1) = psi(x) + 1/x  =>  psi(x) = psi(x+k) - sum_{m=0}^{k-1} 1/(x+m)
        xx = xi
        k = 0
        for _ in range(0, 20):
            if xx < 8.0:
                xx = xx + 1.0
                k = k + 1

        inv = 1.0 / xx
        inv2 = inv * inv
        psi = tl.log(xx) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
        for m in range(0, 20):
            if m < k:
                psi = psi - 1.0 / (xi + m)

        if i < n:
            running = running + psi
            tl.store(out_ptr + i, running, mask=(i < n))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(n)
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
