import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_accurate(x):
    # expm1(x) = exp(x) - 1, accurate for small |x| via a nested-Horner series.
    ax = tl.abs(x)
    small = ax < 0.5
    # Nested form: x*(1 + x/2*(1 + x/3*(1 + x/4*(1 + x/5*(1 + x/6*(1 + x/7*(1 + x/8)))))))
    t = 1.0 + x * (1.0 / 8.0)
    t = 1.0 + x * (1.0 / 7.0) * t
    t = 1.0 + x * (1.0 / 6.0) * t
    t = 1.0 + x * (1.0 / 5.0) * t
    t = 1.0 + x * (1.0 / 4.0) * t
    t = 1.0 + x * (1.0 / 3.0) * t
    t = 1.0 + x * (1.0 / 2.0) * t
    series = x * t
    big = tl.exp(x) - 1.0
    return tl.where(small, series, big)


@triton.jit
def _expm1_erf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    e = _expm1_accurate(x)
    r = tl.erf(e)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_orig = x
        shape = x_orig.shape
        x_flat = x_orig.reshape(-1)
        n_elements = x_flat.numel()
        y_flat = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _expm1_erf_kernel[grid](x_flat, y_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y_flat.reshape(shape)
