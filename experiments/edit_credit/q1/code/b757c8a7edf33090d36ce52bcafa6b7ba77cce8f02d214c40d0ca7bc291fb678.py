import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, I1_TILE: tl.constexpr, I3_TILE: tl.constexpr):
    # x shape: [64, 128, 512, 1024], reduce along dim=1 (size 128)
    # output shape: [64, 1, 512, 1024]
    # Grid: (256,) programs
    # Process in tiles of [I1_TILE x I3_TILE] from x, reduce along I1
    # Total work: 64 * (128/I1_TILE) * 512 * (1024/I3_TILE) tiles
    # Each tile: load [I1_TILE, I3_TILE], but we need full 128 reduction
    # So I1_TILE must be 128 to do the full reduction in one go
    # Instead, let's process one output element at a time but vectorize over i3

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Total output elements: 64 * 512 * 1024 = 33554432
    # Process I3_TILE output elements at a time
    # Number of output tiles: 64 * 512 * (1024 / I3_TILE)
    num_i3_tiles: tl.constexpr = 1024 // I3_TILE
    total_tiles = 64 * 512 * num_i3_tiles
    tiles_per_prog = total_tiles // num_progs

    i1_offsets = tl.arange(0, 128)
    i3_offsets = tl.arange(0, I3_TILE)

    for t in range(tiles_per_prog):
        tile_idx = pid * tiles_per_prog + t
        i3_tile = tile_idx % num_i3_tiles
        rem = tile_idx // num_i3_tiles
        i2 = rem % 512
        i0 = rem // 512

        # Load [128, I3_TILE] from x: x[i0, i1, i2, i3_tile*I3_TILE + i3]
        base = i0 * 128 * 512 * 1024 + i2 * 1024 + i3_tile * I3_TILE
        vals = tl.load(x_ptr + base + i1_offsets[:, None] * 512 * 1024 + i3_offsets[None, :])
        result = tl.log2(tl.max(vals, axis=0))
        out_base = i0 * 512 * 1024 + i2 * 1024 + i3_tile * I3_TILE
        tl.store(out_ptr + out_base + i3_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_kernel[grid](x, out, I1_TILE=128, I3_TILE=32)
        return out
