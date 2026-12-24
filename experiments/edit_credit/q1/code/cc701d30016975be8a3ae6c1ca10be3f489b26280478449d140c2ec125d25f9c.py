import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma approximation for x > 0
    # use series: psi(x) ~ log(x) - 1/(2x) - sum B_{2k}/(2k x^{2k})
    # simpler: use the asymptotic expansion for large x and shift for small x
    # For x >= 1, asymptotic expansion converges well.
    # psi(x) = log(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + ...
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    psi = tl.log(x) - 0.5 * inv_x - (1.0 / 12.0) * inv_x2 \
        + (1.0 / 120.0) * inv_x2 * inv_x2 \
        - (1.0 / 252.0) * inv_x2 * inv_x2 * inv_x2 \
        + (1.0 / 240.0) * inv_x2 * inv_x2 * inv_x2 * inv_x2 \
        - (5.0 / 660.0) * inv_x2 * inv_x2 * inv_x2 * inv_x2 * inv_x2
    result = tl.cumsum(psi, axis=0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
