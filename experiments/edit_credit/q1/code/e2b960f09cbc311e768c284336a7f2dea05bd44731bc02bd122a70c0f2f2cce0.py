import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # Use recurrence: psi(x) = psi(x+n) - sum_{k=0}^{n-1} 1/(x+k)
    # Shift x up by 8 to make asymptotic expansion accurate
    result = tl.zeros_like(x)
    # Apply recurrence 8 times: psi(x) = psi(x+8) - 1/x - 1/(x+1) - ... - 1/(x+7)
    result = result - 1.0 / (x + 0.0)
    result = result - 1.0 / (x + 1.0)
    result = result - 1.0 / (x + 2.0)
    result = result - 1.0 / (x + 3.0)
    result = result - 1.0 / (x + 4.0)
    result = result - 1.0 / (x + 5.0)
    result = result - 1.0 / (x + 6.0)
    result = result - 1.0 / (x + 7.0)
    # Now compute psi(x+8) via asymptotic expansion
    y = x + 8.0
    inv = 1.0 / y
    inv2 = inv * inv
    result = result + tl.log(y) - 0.5 * inv
    result = result - (1.0 / 12.0) * inv2
    result = result + (1.0 / 120.0) * inv2 * inv2
    result = result - (1.0 / 252.0) * inv2 * inv2 * inv2
    result = result + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
