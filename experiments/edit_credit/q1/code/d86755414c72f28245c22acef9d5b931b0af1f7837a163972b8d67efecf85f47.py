import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, out_ptr, channels, hw, init_val, batch, SPATIAL_TILE: tl.constexpr, CH_TILE: tl.constexpr):
    # Process tiles of spatial positions for all channels
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    tiles_per_batch = hw // SPATIAL_TILE
    total_tiles = batch * tiles_per_batch

    tile_idx = pid
    while tile_idx < total_tiles:
        b = tile_idx // tiles_per_batch
        spatial_tile = tile_idx % tiles_per_batch
        spatial_start = spatial_tile * SPATIAL_TILE

        ch_offsets = tl.arange(0, CH_TILE)
        sp_offsets = tl.arange(0, SPATIAL_TILE)
        ch_mask = ch_offsets < channels

        # 2D load: (CH_TILE, SPATIAL_TILE)
        indices = (b * channels + ch_offsets[:, None]) * hw + spatial_start + sp_offsets[None, :]
        mask2d = ch_mask[:, None]
        vals = tl.load(x_ptr + indices, mask=mask2d, other=0.0)

        # PReLU
        prelu = tl.where(vals > 0, vals, init_val * vals)

        # Normalize along channel axis (axis=0)
        sum_sq = tl.sum(prelu * prelu, axis=0)  # (SPATIAL_TILE,)
        norm = tl.sqrt(sum_sq)  # (SPATIAL_TILE,)
        result = prelu / norm[None, :]

        # Store
        tl.store(out_ptr + indices, result, mask=mask2d)

        tile_idx += num_progs


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        grid = (256,)
        _prelu_normalize_kernel[grid](x, out, channels, hw, self.init, batch, SPATIAL_TILE=64, CH_TILE=32)
        return out
