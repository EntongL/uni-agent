import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_abs_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU (tanh approximation)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    gelu = 0.5 * x * (1.0 + tl.math.tanh(inner))
    result = tl.abs(gelu)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_abs_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
