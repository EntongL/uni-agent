import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, DIM1: tl.constexpr, dim2, dim3, total_tiles, TILE_I: tl.constexpr):
    # x shape: (batch, DIM1, dim2, dim3), contiguous.
    # Reduce max over DIM1 (axis=1), output shape (batch, 1, dim2, dim3).
    # Fixed grid of 256 programs.
    d2d3 = dim2 * dim3
    num_pid = tl.num_programs(0)
    pid = tl.program_id(0)
    tiles_per_b = d2d3 // TILE_I

    for tile_idx in range(pid, total_tiles, num_pid):
        b = tile_idx // tiles_per_b
        i_tile = tile_idx % tiles_per_b
        i_start = i_tile * TILE_I
        i_offsets = i_start + tl.arange(0, TILE_I)

        result = tl.full([TILE_I], float('-inf'), dtype=tl.float32)
        for d1 in range(DIM1):
            offsets = (b * DIM1 + d1) * d2d3 + i_offsets
            vals = tl.load(x_ptr + offsets)
            result = tl.maximum(result, vals)

        y = tl.sigmoid(result)
        out_offsets = b * d2d3 + i_offsets
        tl.store(out_ptr + out_offsets, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((batch, 1, dim2, dim3), device=x.device, dtype=x.dtype)
        TILE_I = 128
        d2d3 = dim2 * dim3
        tiles_per_b = d2d3 // TILE_I
        total_tiles = batch * tiles_per_b
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, dim1, dim2, dim3, total_tiles, TILE_I=TILE_I)
        return out
