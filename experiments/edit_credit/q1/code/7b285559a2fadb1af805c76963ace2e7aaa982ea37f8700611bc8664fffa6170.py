import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(X, Out, total_elements, BLOCK: tl.constexpr):
    # Simple element-wise copy to test infrastructure
    num_tiles = (total_elements + BLOCK - 1) // BLOCK
    for tile_idx in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offs = tile_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elements
        vals = tl.load(X + offs, mask=mask, other=0)
        tl.store(Out + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _copy_kernel[grid](x, out, total_elements, BLOCK=BLOCK)
        return out
