import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, dim1, dim2, dim3, TILE: tl.constexpr):
    # Each program handles one (batch, dim1) slice.
    # x shape: (batch, dim1, dim2, dim3), contiguous.
    # Reduce max over dim1 (axis=1), output shape (batch, 1, dim2, dim3).
    batch = tl.num_programs(0)  # not used directly; grid is (batch*dim1,)
    prog = tl.program_id(0)
    b = prog // dim1
    # loop over dim1 in tiles
    # total elements per (b, d2, d3) column along dim1 = dim1
    # We reduce over dim1 for each (b, d2, d3).
    # Strategy: each program handles one b, loops over all (d2, d3) elements,
    # and for each reduces over dim1.
    # That's too much work per program. Instead, grid over (batch * dim2 * dim3)
    # is too large. Let's grid over batch * dim1 and each program handles
    # a tile of (dim2, dim3) for one (b, d1) slice, then we need cross-program
    # reduction over dim1.
    #
    # Simpler approach: grid = (batch * num_tiles_over_d2d3,)
    # Each program handles one b and a tile of d2*d3 elements, reducing over all of dim1.
    # dim1=128, dim2=512, dim3=1024. d2*d3 = 524288 elements per b.
    # With TILE=4096, that's 128 tiles per b. batch=64. grid = 64*128 = 8192. OK.
    # But each tile loads 128*4096 = 524288 elements. That's a lot.
    #
    # Alternative: grid = (batch * dim1 * num_tiles_over_d2d3,)
    # Each program handles one (b, d1) and a tile of d2*d3.
    # Then we need to reduce max across dim1 programs. Use atomic_max.
    # But atomic_max on float is tricky. Let's use a two-pass approach.
    #
    # Actually, simplest: since dim1=128 is small, just loop over all of dim1
    # within each program. Grid over (batch * tiles_of_d2d3).
    # Each program: for a given b and tile of (d2,d3) elements,
    # load the full dim1=128 slice for those elements, reduce max, apply sigmoid.
    #
    # Let's flatten d2*d3 into a 1D index.
    # For element index i in [0, dim2*dim3):
    #   d2 = i // dim3, d3 = i % dim3
    #   x[b, d1, d2, d3] is at offset b*dim1*dim2*dim3 + d1*dim2*dim3 + d2*dim3 + d3
    #   = (b*dim1 + d1)*dim2*dim3 + i
    # So for fixed b and i, the dim1 slice is at offsets:
    #   (b*dim1 + d1)*dim2*dim3 + i for d1 in [0, dim1)
    # These are strided by dim2*dim3.
    #
    # Load: for a tile of TILE elements along i, and all dim1=128 values:
    #   offsets = (b*dim1 + d1)*dim2*dim3 + (tile_start + arange(TILE))
    #   for d1 in range(dim1)
    # That's a 2D load: (dim1, TILE) with stride dim2*dim3 along dim1.

    d2d3 = dim2 * dim3
    tile_start = (prog % (d2d3 // TILE)) * TILE
    # Actually grid should be batch * (d2d3 // TILE)
    # Let me restructure: grid = (batch * (d2d3 // TILE),)
    # prog -> b = prog // (d2d3 // TILE), tile_idx = prog % (d2d3 // TILE)

    num_tiles = d2d3 // TILE
    b = prog // num_tiles
    tile_idx = prog % num_tiles
    i_start = tile_idx * TILE
    i_offsets = i_start + tl.arange(0, TILE)

    # Load (dim1, TILE) block: x[b, d1, d2, d3] for all d1, tiled d2*d3
    # offset = (b * dim1 + d1) * d2d3 + i
    # = b * dim1 * d2d3 + d1 * d2d3 + i
    d1_offsets = tl.arange(0, TILE)  # reuse, dim1 <= TILE typically
    # We need dim1 rows. Load as 2D: rows = dim1, cols = TILE
    # But dim1 might not equal TILE. Use a separate arange.
    # Since dim1=128 and TILE=4096, we can load a (128, TILE) block.
    # offset[d1, i] = b * dim1 * d2d3 + d1 * d2d3 + i_start + i
    base = b * dim1 * d2d3 + i_start
    # 2D load: (dim1, TILE)
    d1_idx = tl.arange(0, TILE)  # we'll mask to dim1
    # Actually let's just use a loop over dim1 in chunks to keep register usage low.
    # Or load the full (dim1, TILE) if dim1*TILE fits.
    # dim1=128, TILE=4096 -> 524288 floats = 2MB. Too much for registers.
    # Loop over dim1 in chunks of CHUNK.
    CHUNK: tl.constexpr = 32
    result = tl.full([TILE], float('-inf'), dtype=tl.float32)
    for d1_chunk in range(0, dim1, CHUNK):
        d1_range = d1_chunk + tl.arange(0, CHUNK)
        # offsets: (CHUNK, TILE)
        offsets = (base + d1_range[:, None] * d2d3) + i_offsets[None, :]
        vals = tl.load(x_ptr + offsets)
        chunk_max = tl.max(vals, axis=0)  # (TILE,)
        result = tl.maximum(result, chunk_max)

    # Apply sigmoid
    y = tl.sigmoid(result)
    # Store to out[b, 0, d2, d3] -> out offset = b * d2d3 + i
    out_offsets = b * d2d3 + i_offsets
    tl.store(out_ptr + out_offsets, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # shape: (batch, dim1, dim2, dim3) = (64, 128, 512, 1024)
        batch, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((batch, 1, dim2, dim3), device=x.device, dtype=x.dtype)
        TILE = 4096
        d2d3 = dim2 * dim3
        num_tiles = d2d3 // TILE
        grid = (batch * num_tiles,)
        _max_sigmoid_kernel[grid](x, out, dim1, dim2, dim3, TILE=TILE)
        return out
