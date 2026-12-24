import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, numel):
    # x is complex64, total complex elements = numel
    # output is float32 with last dim 2, total elements = 2 * numel
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    TILE = 1024
    # loop over tiles
    for tile_idx in range(pid, numel // TILE, num_progs):
        base = tile_idx * TILE
        offs = base + tl.arange(0, TILE)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        result = tl.exp(x)
        real = tl.real(result)
        imag = tl.imag(result)
        out_offs = base * 2 + tl.arange(0, TILE)
        tl.store(out_ptr + out_offs, real, mask=mask)
        tl.store(out_ptr + out_offs + 1, imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        grid = (256,)
        _exp_view_as_real_kernel[grid](x, out, numel)
        return out
