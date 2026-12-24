import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, dim1, dim2, dim3, total_tiles, TILE_I: tl.constexpr, CHUNK_D1: tl.constexpr):
    # x shape: (batch, dim1, dim2, dim3), contiguous.
    # Reduce max over dim1 (axis=1), output shape (batch, 1, dim2, dim3).
    # Fixed grid of 256 programs. Each program loops over its share of tiles.
    # total_tiles = batch * (d2d3 // TILE_I)
    d2d3 = dim2 * dim3
    num_pid = tl.num_programs(0)
    pid = tl.program_id(0)

    for tile_idx in range(pid, total_tiles, num_pid):
        b = tile_idx // (d2d3 // TILE_I)
        i_tile = tile_idx % (d2d3 // TILE_I)
        i_start = i_tile * TILE_I
        i_offsets = i_start + tl.arange(0, TILE_I)

        base = b * dim1 * d2d3
        result = tl.full([TILE_I], float('-inf'), dtype=tl.float32)
        for d1_chunk in range(0, dim1, CHUNK_D1):
            d1_range = d1_chunk + tl.arange(0, CHUNK_D1)
            offsets = (base + d1_range[:, None] * d2d3) + i_offsets[None, :]
            vals = tl.load(x_ptr + offsets)
            chunk_max = tl.max(vals, axis=0)
            result = tl.maximum(result, chunk_max)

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
        TILE_I = 256
        CHUNK_D1 = 16
        d2d3 = dim2 * dim3
        tiles_per_b = d2d3 // TILE_I
        total_tiles = batch * tiles_per_b
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, dim1, dim2, dim3, total_tiles, TILE_I=TILE_I, CHUNK_D1=CHUNK_D1)
        return out
