import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, height, width, batch_size):
    # Fixed grid of 256 programs, loop over tiles using tl.num_programs(0)
    # x shape: (batch_size, input_size=3, height, width)
    # reduction over dim=1 (the 3 channels)
    # result = var + x where var = std(x, dim=1)^2
    input_size = 3
    hw = height * width
    total_pairs = batch_size * hw  # total (batch, hw) positions

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    TILE = 4096
    # Each program handles a range of hw-indices (flattened batch*hw)
    # Process in tiles of TILE elements
    # Total tiles = ceil(total_pairs / TILE)
    # Program p handles tiles: p, p+num_progs, p+2*num_progs, ...

    for tile_start in range(pid * TILE, total_pairs, num_progs * TILE):
        tile_end = tl.minimum(tile_start + TILE, total_pairs)
        # Load a tile of indices
        offsets = tile_start + tl.arange(0, TILE)
        mask = offsets < tile_end

        b = offsets // hw
        hw_id = offsets % hw
        base = b * input_size * hw + hw_id

        v0 = tl.load(x_ptr + base + 0 * hw, mask=mask, other=0.0)
        v1 = tl.load(x_ptr + base + 1 * hw, mask=mask, other=0.0)
        v2 = tl.load(x_ptr + base + 2 * hw, mask=mask, other=0.0)

        mean = (v0 + v1 + v2) / 3.0
        var = ((v0 - mean) * (v0 - mean) + (v1 - mean) * (v1 - mean) + (v2 - mean) * (v2 - mean)) / 3.0

        tl.store(out_ptr + base + 0 * hw, var + v0, mask=mask)
        tl.store(out_ptr + base + 1 * hw, var + v1, mask=mask)
        tl.store(out_ptr + base + 2 * hw, var + v2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty_like(x)
        hw = height * width
        grid = (256,)
        _std_addcmul_kernel[grid](x, out, height, width, batch_size)
        return out
