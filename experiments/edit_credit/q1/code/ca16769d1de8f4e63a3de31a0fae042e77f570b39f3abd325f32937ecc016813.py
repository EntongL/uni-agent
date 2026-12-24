import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_dim0_kernel(X_ptr, OUT_ptr,
                            SPATIAL_TOTAL,
                            D0,
                            TILE_SPATIAL: tl.constexpr,
                            DEPTH_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    spatial_start = pid * TILE_SPATIAL

    depth_idx = tl.arange(0, DEPTH_BLOCK)      # (DEPTH_BLOCK,)
    spatial_idx = tl.arange(0, TILE_SPATIAL)   # (TILE_SPATIAL,)

    depth_offsets = depth_idx[:, None]             # (DEPTH_BLOCK, 1)
    spatial_offsets = spatial_idx[None, :]         # (1, TILE_SPATIAL)

    ptrs = X_ptr + depth_offsets * SPATIAL_TOTAL + (spatial_start + spatial_offsets)

    mask = (depth_idx < D0)[:, None]               # (DEPTH_BLOCK, 1)

    x_tile = tl.load(ptrs, mask=mask, other=0.0)   # (DEPTH_BLOCK, TILE_SPATIAL)
    x_tile = tl.abs(x_tile)
    x_tile = tl.where(mask, x_tile, 0.0)

    x_cumsum = tl.cumsum(x_tile, axis=0)           # (DEPTH_BLOCK, TILE_SPATIAL)

    out_ptrs = OUT_ptr + depth_offsets * SPATIAL_TOTAL + (spatial_start + spatial_offsets)
    tl.store(out_ptrs, x_cumsum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        D0 = x_shape[0]
        # spatial total = product of remaining dims
        SPATIAL_TOTAL = 1
        for d in x_shape[1:]:
            SPATIAL_TOTAL *= d

        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)

        # choose DEPTH_BLOCK as next power of 2 >= D0
        DEPTH_BLOCK = 1
        while DEPTH_BLOCK < D0:
            DEPTH_BLOCK *= 2

        TILE_SPATIAL = 256
        # ensure we don't overshoot spatial total; but SPATIAL_TOTAL is multiple of TILE_SPATIAL here
        num_spatial_tiles = triton.cdiv(SPATIAL_TOTAL, TILE_SPATIAL)

        grid = (num_spatial_tiles,)
        _abs_cumsum_dim0_kernel[grid](
            x_contig, out,
            SPATIAL_TOTAL,
            D0,
            TILE_SPATIAL=TILE_SPATIAL,
            DEPTH_BLOCK=DEPTH_BLOCK,
        )
        return out
