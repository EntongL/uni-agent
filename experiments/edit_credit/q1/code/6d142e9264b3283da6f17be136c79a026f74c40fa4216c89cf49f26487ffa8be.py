import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_div2_kernel(X, Y, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(X + offs, mask=mask)
    y = tl.sin(x) / 2.0
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        x_c = x.contiguous()
        total_elems = x_c.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _sin_div2_kernel[grid](x_c, y, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return y
