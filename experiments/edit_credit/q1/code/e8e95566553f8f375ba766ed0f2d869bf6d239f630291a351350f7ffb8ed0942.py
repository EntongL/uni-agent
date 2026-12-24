import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via series: psi(x) for x > 0
    # Use the asymptotic expansion / recurrence.
    # Shift x up until x >= 8, then use asymptotic series.
    y = x
    # recurrence: psi(x+1) = psi(x) + 1/x  =>  psi(x) = psi(x+k) - sum_{i=0}^{k-1} 1/(x+i)
    k = 8 - tl.minimum(x, 8.0)
    # We need integer number of steps; use a fixed loop.
    # Do up to 8 shifts.
    for i in tl.range(0, 8):
        shift = tl.where((y < 8.0) & (i < 8), 1.0, 0.0)
        y = y + shift
    # Now y >= 8 (for x>0). For x that were 0 (from abs), handle separately.
    # asymptotic expansion of digamma:
    # psi(y) ~ ln(y) - 1/(2y) - 1/(12y^2) + 1/(120y^4) - 1/(252y^6) + 1/(240y^8)
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    result = tl.log(y) - 0.5 * inv_y - (1.0 / 12.0) * inv_y2
    result = result + (1.0 / 120.0) * inv_y2 * inv_y2
    result = result - (1.0 / 252.0) * inv_y2 * inv_y2 * inv_y2
    result = result + (1.0 / 240.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2
    # subtract the recurrence sum: psi(x) = psi(y) - sum_{j=0}^{k-1} 1/(x+j)
    # Recompute: we shifted from x to y, so psi(x) = psi(y) - sum 1/(x+j) for j where we shifted
    # Actually: psi(y) = psi(x) + sum_{j=0}^{k-1} 1/(x+j)  =>  psi(x) = psi(y) - sum
    # We need to sum 1/(x+j) for the j steps we took.
    # Since we did up to 8 shifts, sum over j=0..7 where x+j < 8
    corr = tl.zeros([BLOCK], dtype=x.dtype)
    for j in tl.range(0, 8):
        denom = x + j
        term = tl.where((denom < 8.0) & (denom > 0.0), 1.0 / denom, 0.0)
        corr = corr + term
    result = result - corr
    # Handle x == 0: digamma(0) is -inf, but abs gives 0 only for input 0.
    # torch.digamma(0) = -inf. Keep as is (log(0) = -inf handled by y shift).
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
