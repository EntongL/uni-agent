import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x, n):
    # Numerical digamma approximation (Lanczos-style series)
    # For x > 0: psi(x) = log(x) - 0.5/x - sum_{k=1}^{inf} B_{2k} / (2k * x^{2k})
    # Use the asymptotic expansion for large x, and reflection for small x.
    # Simpler: use the series representation
    # psi(x) = -gamma - 1/x + sum_{k=1}^{inf} x / (k * (k + x))
    # For convergence we use: psi(x) = log(x) - 1/(2x) - sum_{k=1}^{N} B_{2k}/(2k x^{2k})
    # Bernoulli numbers: B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    result = tl.log(x) - 0.5 / x
    x2 = x * x
    result = result - (1.0 / 6.0) / (2.0 * x2)
    result = result + (1.0 / 30.0) / (4.0 * x2 * x2)
    result = result - (1.0 / 42.0) / (6.0 * x2 * x2 * x2)
    result = result + (1.0 / 30.0) / (8.0 * x2 * x2 * x2 * x2)
    return result


@triton.jit
def digamma_cumsum_kernel(
    x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    d = _digamma(x, n)
    result = tl.cumsum(d, axis=0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (1,)
        digamma_cumsum_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
