import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, n_elements, fill_value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    tile_idx = tl.program_id(0)
    step = num_progs
    while tile_idx * BLOCK < n_elements:
        offs = tile_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        result = tl.where(x == 0, tl.full((BLOCK,), fill_value, dtype=x.dtype), x)
        tl.store(out_ptr + offs, result, mask=mask)
        tile_idx += step


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, n_elements, self.fill_value, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
