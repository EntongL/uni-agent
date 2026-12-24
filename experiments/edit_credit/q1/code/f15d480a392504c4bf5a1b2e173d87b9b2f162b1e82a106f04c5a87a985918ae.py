import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_square_kernel(x_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * block_size + tl.arange(0, block_size)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.maximum(x, 0)
    result = result * result
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 4096
        grid = (triton.cdiv(n_elements, block_size),)
        _relu_square_kernel[grid](x, out, n_elements, block_size=block_size)
        return out
