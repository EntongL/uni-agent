import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sqrt_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    # sigmoid = 1 / (1 + exp(-x))
    s = tl.sigmoid(x)
    r = tl.sqrt(s)
    tl.store(y_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _sigmoid_sqrt_kernel[grid](x, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y
