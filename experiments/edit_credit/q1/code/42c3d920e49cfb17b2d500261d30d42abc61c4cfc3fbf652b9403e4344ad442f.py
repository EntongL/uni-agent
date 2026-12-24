import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_sub_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each loops over tiles via tl.program_id / tl.num_programs.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.floor(x) - 1.0
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return y
        BLOCK_SIZE = 1024
        grid = (256,)
        _floor_sub_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
