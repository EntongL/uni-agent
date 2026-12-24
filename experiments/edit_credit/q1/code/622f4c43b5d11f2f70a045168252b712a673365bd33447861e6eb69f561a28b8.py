import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanhshrink_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    y = x - tl.tanh(x)
    out_ptr = OUT + block_offset
    tl.store(out_ptr, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanhshrink_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
