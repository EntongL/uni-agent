import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    # digamma via Lanczos / series: psi(x) for x > 0
    # Use the identity: psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # For small x, shift up by integer to x + m then subtract harmonic terms.
    # Shift to ensure x >= 8 for convergence of the asymptotic series.
    y = x
    # Shift small values up
    m = tl.where(y < 8.0, 8.0 - y, 0.0).to(tl.int32)
    y = y + m
    # psi(y) asymptotic: log(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4) - 1/(252 y^6) + 1/(240 y^8) - 5/(660 y^10)
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    psi_y = (tl.log(y) - 0.5 * inv_y
             - (1.0 / 12.0) * inv_y2
             + (1.0 / 120.0) * inv_y2 * inv_y2
             - (1.0 / 252.0) * inv_y2 * inv_y2 * inv_y2
             + (1.0 / 240.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2
             - (5.0 / 660.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2)
    # Subtract harmonic correction for the shift: psi(x) = psi(x+m) - sum_{i=0}^{m-1} 1/(x+i)
    # m is an integer 0..8
    result = psi_y
    xx = x
    result = tl.where(m > 0, result - 1.0 / xx, result)
    result = tl.where(m > 1, result - 1.0 / (xx + 1.0), result)
    result = tl.where(m > 2, result - 1.0 / (xx + 2.0), result)
    result = tl.where(m > 3, result - 1.0 / (xx + 3.0), result)
    result = tl.where(m > 4, result - 1.0 / (xx + 4.0), result)
    result = tl.where(m > 5, result - 1.0 / (xx + 5.0), result)
    result = tl.where(m > 6, result - 1.0 / (xx + 6.0), result)
    result = tl.where(m > 7, result - 1.0 / (xx + 7.0), result)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
