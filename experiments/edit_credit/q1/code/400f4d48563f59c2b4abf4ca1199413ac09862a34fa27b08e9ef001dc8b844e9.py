import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_ceil_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    e = tl.exp(x)
    c = tl.ceil(e)
    tl.store(Y + offsets, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        if n_elements <= BLOCK_SIZE:
            BLOCK_SIZE = triton.next_power_of_2(max(1, n_elements))
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_ceil_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
