import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # out[i] = sum_{j<=i} digamma(x[j])
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)

    # Compute digamma via upward shift + asymptotic expansion.
    # psi(x+1) = psi(x) + 1/x  =>  psi(x) = psi(x+k) - sum_{m=0}^{k-1} 1/(x+m)
    # Shift so that xx = x + k >= 8, then use asymptotic series for psi(xx).
    xx = x
    k = tl.zeros([BLOCK], dtype=tl.int32)
    for _ in range(0, 20):
        need = xx < 8.0
        xx = tl.where(need, xx + 1.0, xx)
        k = tl.where(need, k + 1, k)

    inv = 1.0 / xx
    inv2 = inv * inv
    # psi(xx) ~ ln(xx) - 1/(2 xx) - 1/(12 xx^2) + 1/(120 xx^4) - 1/(252 xx^6)
    psi = tl.log(xx) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))

    # Step back down: psi(x) = psi(xx) - sum_{m=0}^{k-1} 1/(x+m)
    for m in range(0, 20):
        active = (m < k) & mask
        term = tl.where(active, 1.0 / (x + m), 0.0)
        psi = tl.where(active, psi - term, psi)

    # Inclusive prefix scan element-by-element (f64 not supported by
    # tl.cumsum on this backend).  result[i] = sum_{j<=i} psi[j].
    result = tl.zeros([BLOCK], dtype=x.dtype)
    running = tl.zeros([BLOCK], dtype=x.dtype)
    for i in range(0, BLOCK):
        sel = (offs == i) & mask
        running = tl.where(sel, running + psi, running)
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
