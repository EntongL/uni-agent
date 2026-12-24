import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sinc_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh
    t = tl.math.tanh(x)
    # torch.sinc(x) = sin(pi * x) / (pi * x), with sinc(0) = 1
    pi = 3.14159265358979323846
    y = pi * t
    result = tl.where(y == 0, 1.0, tl.sin(y) / y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _tanh_sinc_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
