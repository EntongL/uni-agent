import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_mul_kernel(x_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * block_size
    mask = offset + tl.arange(0, block_size) < n_elements
    x = tl.load(x_ptr + offset + tl.arange(0, block_size), mask=mask)
    result = x * x * 2
    tl.store(out_ptr + offset + tl.arange(0, block_size), result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _square_mul_kernel[grid](x, out, n_elements, block_size=block_size)
        return out
