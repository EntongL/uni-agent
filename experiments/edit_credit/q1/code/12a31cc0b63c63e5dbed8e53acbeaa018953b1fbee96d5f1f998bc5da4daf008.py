import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < n_elements
    x = tl.load(x_ptr + block_offsets, mask=mask)
    # SiLU(x) = x * sigmoid(x); then sigmoid of that result.
    sig_x = tl.sigmoid(x)
    silu_x = x * sig_x
    out = tl.sigmoid(silu_x)
    tl.store(y_ptr + block_offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_sigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
