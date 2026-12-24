import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_as(x):
    # Abramowitz & Stegun 7.1.26 approximation of erf(x), max abs err ~1.5e-7.
    # erf(x) = sign(x) * (1 - (a1 t + a2 t^2 + a3 t^3 + a4 t^4 + a5 t^5) * exp(-x^2))
    # t = 1 / (1 + p * |x|), p = 0.3275911
    ax = tl.abs(x)
    p = 0.3275911
    t = 1.0 / (1.0 + p * ax)
    a1 = 0.254829592
    a2 = -0.284496336
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    # poly = t*(a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))
    poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    y = 1.0 - poly * tl.exp(-(ax * ax))
    return tl.where(x < 0, -y, y)


@triton.jit
def _gelu_sigmoid_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_off < n_elements
    x = tl.load(X + block_off, mask=mask)
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    ev = _erf_as(x / sqrt2)
    gelu = 0.5 * x * (1.0 + ev)
    # sigmoid(gelu)
    y = 1.0 / (1.0 + tl.exp(-gelu))
    tl.store(OUT + block_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_sigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
