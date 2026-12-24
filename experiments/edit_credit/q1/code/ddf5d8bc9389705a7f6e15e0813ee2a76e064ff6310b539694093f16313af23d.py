import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via series: psi(x) = log(x) - 1/(2x) - sum_{k=1}^{inf} (-1)^k B_{2k}/(2k x^{2k})
    # Use rational approximation for numerical stability across positive reals.
    # psi(x) ~ ln(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + 1/(240x^8)
    inv = 1.0 / x
    inv2 = inv * inv
    psi = tl.log(x) - 0.5 * inv - (1.0 / 12.0) * inv2 \
        + (1.0 / 120.0) * inv2 * inv2 \
        - (1.0 / 252.0) * inv2 * inv2 * inv2 \
        + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
    acc = tl.cumsum(psi, axis=0)
    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
