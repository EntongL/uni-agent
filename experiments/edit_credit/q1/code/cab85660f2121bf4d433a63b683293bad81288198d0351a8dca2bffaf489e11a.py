import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via reflection/series: psi(x) for positive x
    # Use the asymptotic + recurrence form valid for all positive x:
    # psi(x) = log(x) - 1/(2x) - sum_{k=1}^{inf} B_{2k}/(2k x^{2k})
    # For small integer x this is inaccurate, so instead use:
    # psi(x+1) = psi(x) + 1/x, and psi(1) = -gamma
    # Build up from a large shift using the asymptotic expansion.
    # Shift x up by n so that x+n is large, apply asymptotic, then step back.
    n_shift = 8
    y = x + n_shift
    inv = 1.0 / y
    inv2 = inv * inv
    # asymptotic expansion of psi(y) for large y
    psi = tl.log(y) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0)))
    # step back: psi(y - k) = psi(y) - sum_{i=0}^{k-1} 1/(y - i)
    # y = x + n_shift, we want psi(x)
    # psi(x) = psi(y) - sum_{i=0}^{n_shift-1} 1/(x + i + 1)
    acc = tl.zeros_like(x)
    for i in tl.range(0, n_shift):
        acc += 1.0 / (x + i + 1.0)
    psi = psi - acc
    tl.store(out_ptr + offs, psi, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
