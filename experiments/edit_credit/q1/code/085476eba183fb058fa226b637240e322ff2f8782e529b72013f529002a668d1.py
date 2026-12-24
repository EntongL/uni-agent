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
    # digamma via series: psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # For x >= 1 this converges well. Use a sufficient number of terms.
    # Bernoulli numbers B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730
    result = tl.log(x) - 0.5 / x
    inv_x2 = 1.0 / (x * x)
    term = inv_x2
    result = result - (1.0 / 6.0) * term
    term = term * inv_x2
    result = result - (-1.0 / 30.0) * term
    term = term * inv_x2
    result = result - (1.0 / 42.0) * term
    term = term * inv_x2
    result = result - (-1.0 / 30.0) * term
    term = term * inv_x2
    result = result - (5.0 / 66.0) * term
    term = term * inv_x2
    result = result - (-691.0 / 2730.0) * term
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
