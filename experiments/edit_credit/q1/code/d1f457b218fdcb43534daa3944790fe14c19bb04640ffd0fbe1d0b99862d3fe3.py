import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    x = tl.abs(x)

    # small x: psi(x) = log(x) - 1/x + sum_{k=1}^{inf} (1/k - 1/(k+x))
    small = tl.where(x < 8.0, x * 0.0, 0.0)
    for k in range(1, 100):
        small += 1.0 / k - 1.0 / (k + x)
    small = tl.log(x) - 1.0 / x + small

    # large x: psi(x) = log(x) - 1/(2x) - sum_{n=1}  B_{2n} / (2n x^{2n})
    inv_x = 1.0 / x
    log_x = tl.log(x)
    large = log_x - 0.5 * inv_x
    x2 = inv_x * inv_x
    # Bernoulli coefficients: B2/2, B4/4, B6/6, B8/8, B10/10
    large = large - (1.0 / 6.0) * x2
    large = large - (1.0 / 30.0) * x2 * x2
    large = large + (1.0 / 42.0) * x2 * x2 * x2
    large = large - (1.0 / 30.0) * x2 * x2 * x2 * x2
    large = large + (5.0 / 66.0) * x2 * x2 * x2 * x2 * x2

    result = tl.where(x < 8.0, small, large)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
