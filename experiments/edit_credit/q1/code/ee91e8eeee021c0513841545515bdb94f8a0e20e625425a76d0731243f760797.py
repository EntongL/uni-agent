import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr):
    # x shape: [64, 128, 512, 1024], reduce along dim=1 (size 128)
    # output shape: [64, 1, 512, 1024]
    # Grid: (256,) programs
    # Each program handles a portion of the output
    # Total output: 64 * 512 * 1024 = 33554432 elements
    # Strategy: each program handles a tile of [I1_TILE x I3_TILE] output elements
    # I1 is the reduction dim (128), I3 is 1024
    # Use I3_TILE=128, so each output tile is 128 elements
    # Total tiles: 64 * 512 * (1024/128) = 64 * 512 * 8 = 262144
    # With 256 programs, each handles 262144/256 = 1024 tiles

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    I3_TILE = 128
    num_i3_tiles = 1024 // I3_TILE  # 8
    total_tiles = 64 * 512 * num_i3_tiles  # 262144
    tiles_per_prog = total_tiles // num_progs  # 1024

    i1_offsets = tl.arange(0, 128)
    i3_offsets = tl.arange(0, I3_TILE)

    for t in range(tiles_per_prog):
        tile_idx = pid * tiles_per_prog + t
        # tile_idx -> (i0, i2, i3_tile)
        i3_tile = tile_idx % num_i3_tiles
        i2 = (tile_idx // num_i3_tiles) % 512
        i0 = tile_idx // (num_i3_tiles * 512)

        # Load [128, 128] block from x
        # x[i0, i1, i2, i3_tile*128 + i3_offset]
        base = i0 * 128 * 512 * 1024 + i2 * 1024 + i3_tile * I3_TILE
        vals = tl.load(x_ptr + base + i1_offsets[:, None] * 512 * 1024 + i3_offsets[None, :])
        # Max along axis 0 (the 128 reduction dim)
        result = tl.log2(tl.max(vals, axis=0))
        # Store to out[i0, 0, i2, i3_tile*128 + i3_offset]
        out_base = i0 * 512 * 1024 + i2 * 1024 + i3_tile * I3_TILE
        tl.store(out_ptr + out_base + i3_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_kernel[grid](x, out)
        return out
