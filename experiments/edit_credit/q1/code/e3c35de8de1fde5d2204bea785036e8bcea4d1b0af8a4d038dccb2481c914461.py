import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_sin_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # softplus with beta=1, threshold=20: log(1+exp(x)) where x<threshold else x
    sp = tl.where(x < 20.0, tl.log(1.0 + tl.exp(x)), x)
    y = tl.sin(sp)
    tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_sin_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
