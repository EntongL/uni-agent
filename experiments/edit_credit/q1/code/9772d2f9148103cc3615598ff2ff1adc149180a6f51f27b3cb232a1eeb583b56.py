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
    # Digamma via asymptotic expansion: psi(x) ~ log(x) - 1/(2x) - sum B_{2k}/(2k x^{2k})
    # Shift to large argument for convergence: psi(x) = psi(x+N) - sum_{i=0}^{N-1} 1/(x+i)
    # Use N=10 for good convergence, then asymptotic series on x+10
    y = x + 10.0
    # Subtract the recurrence terms: psi(x) = psi(y) - 1/x - 1/(x+1) - ... - 1/(x+9)
    corr = tl.zeros_like(x)
    for i in tl.static_range(10):
        corr = corr + 1.0 / (x + i)
    # Asymptotic series for psi(y): log(y) - 1/(2y) - sum_{k=1}^{K} B_{2k}/(2k * y^{2k})
    # Bernoulli numbers: B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    result = tl.log(y) - 0.5 * inv_y
    result = result - (1.0 / 6.0) * inv_y2
    result = result + (1.0 / 30.0) * inv_y2 * inv_y2
    result = result - (1.0 / 42.0) * inv_y2 * inv_y2 * inv_y2
    result = result + (1.0 / 30.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2
    result = result - (5.0 / 66.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    result = result + (691.0 / 2730.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    result = result - corr
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
