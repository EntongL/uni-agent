import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softplus_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for tile_start in range(pid * BLOCK_SIZE, n_elements, num_programs * BLOCK_SIZE):
        offsets = tile_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        lx = tl.log(x)
        # softplus(z) = log(1 + exp(z)), numerically stable
        y = tl.where(lx > 20.0, lx, tl.log(1.0 + tl.exp(lx)))
        tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _log_softplus_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
