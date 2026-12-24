import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # out[i] = sum_{j<=i} digamma(x[j])
    # f64 is not supported by tl.cumsum / tl.sum on this backend, so the
    # inclusive scan is done with a scalar running sum.  `running` is an
    # explicit fp64 scalar (0-d scalar reduce); each element is extracted
    # with an explicit f64 scalar reduce.
    offs = tl.arange(0, BLOCK)
    one = tl.arange(0, 1)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)

    # digamma(x) via upward shift + asymptotic expansion.
    # psi(x+1) = psi(x) + 1/x  =>  psi(x) = psi(x+k) - sum_{m=0}^{k-1} 1/(x+m)
    xx = x
    k = tl.zeros([BLOCK], dtype=tl.int32)
    for _ in range(0, 20):
        need = xx < 8.0
        xx = tl.where(need, xx + 1.0, xx)
        k = tl.where(need, k + 1, k)

    inv = 1.0 / xx
    inv2 = inv * inv
    psi = tl.log(xx) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
    for m in range(0, 20):
        active = (m < k) & mask
        psi = tl.where(active, psi - 1.0 / (x + m), psi)

    # Inclusive scan via scalar running sum.
    zero = tl.full([1], 0.0, dtype=tl.float64)
    running = tl.max(zero, axis=0)  # explicit fp64 scalar
    result = tl.zeros([BLOCK], dtype=x.dtype)
    for i in range(0, BLOCK):
        e = tl.where(offs == i, psi, 0.0)
        s = tl.max(tl.where(one < 1, e, 0.0), axis=0)
        if i < n:
            running = running + s
        result = tl.where(offs == i, running, result)

    tl.store(out_ptr + offs, result, mask=mask)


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
