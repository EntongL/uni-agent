import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_leaky_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # LeakyReLU with default negative_slope=0.01: since x is already non-negative
    # after abs, the result is simply x.
    y = tl.where(x > 0, x, x * 0.01)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_leaky_relu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
