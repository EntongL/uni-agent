import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_sub_kernel(x_ptr, y_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * block_size
    mask = offset + tl.arange(0, block_size) < n_elements
    x = tl.load(x_ptr + offset + tl.arange(0, block_size), mask=mask)
    y = tl.load(y_ptr + offset + tl.arange(0, block_size), mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    result = x - y
    tl.store(out_ptr + offset + tl.arange(0, block_size), result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _relu6_sub_kernel[grid](x, y, out, n_elements, block_size=block_size)
        return out
