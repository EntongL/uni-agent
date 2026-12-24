import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n):
    # out[i] = sum_{j<=i} digamma(x[j])
    # f64 is not supported by tl.cumsum / tl.sum / tl.max on this backend,
    # so the inclusive scan is done with a serial prefix sum: a scalar
    # index and a scalar running sum, using only tl.load / tl.store / + /
    # tl.log, all of which accept f64.
    # The running sum must be f64 from the very start so its loop-carried
    # type is consistent; use an f64 scalar literal.
    running = tl.full([1], 0.0, dtype=tl.float64)[0]
    i = 0
    while i < n:
        x = tl.load(x_ptr + i)

        # digamma(x) via upward shift + asymptotic expansion.
        # psi(x+1) = psi(x) + 1/x  =>  psi(x) = psi(x+k) - sum_{m=0}^{k-1} 1/(x+m)
        xx = x
        k = 0
        while xx < 8.0:
            xx = xx + 1.0
            k = k + 1

        inv = 1.0 / xx
        inv2 = inv * inv
        psi = tl.log(xx) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
        m = 0
        while m < k:
            psi = psi - 1.0 / (x + m)
            m = m + 1

        running = running + psi
        tl.store(out_ptr + i, running)
        i = i + 1


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty_like(x)
        _digamma_cumsum_kernel[(1,)](x, out, n)
        return out
