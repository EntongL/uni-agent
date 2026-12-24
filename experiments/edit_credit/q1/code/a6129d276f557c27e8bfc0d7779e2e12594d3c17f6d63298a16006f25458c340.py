import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_sub_one_kernel(x_ptr, out_ptr, total_size, TILE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * TILE
    offs = start + tl.arange(0, TILE)
    mask = offs < total_size
    vals = tl.load(x_ptr + offs, mask=mask)
    result = tl.floor(vals) - 1
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total_size = x.numel()
        grid_size = 256
        _floor_sub_one_kernel[(grid_size,)](x, out, total_size, TILE=1)
        return out
