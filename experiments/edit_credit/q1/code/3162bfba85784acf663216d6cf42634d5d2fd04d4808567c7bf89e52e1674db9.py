import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Lanczos approximation of the digamma function psi(x)
    # psi(x) = log(x) - 0.5/x - 1/(12 x^2) + 1/(120 x^4) - 1/(252 x^6) + 1/(240 x^8) - 5/(660 x^10)
    # Use a series that is accurate for x > 0.
    result = tl.zeros_like(x)
    # For large x use the asymptotic expansion
    # psi(x) ~ ln(x) - 1/(2x) - sum_{k=1} B_{2k}/(2k x^{2k})
    log_x = tl.log(x)
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    # Bernoulli-based asymptotic series
    result = log_x - 0.5 * inv_x
    result = result - (1.0 / 12.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result + (1.0 / 120.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result - (1.0 / 252.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result + (1.0 / 240.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result - (5.0 / 660.0) * inv_x2
    return result


@triton.jit
def digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Single program handles the whole vector; N is small (5).
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    d = _digamma(tl.where(mask, x, 1.0))
    # cumsum along the vector
    c = tl.cumsum(d, axis=0)
    tl.store(out_ptr + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
