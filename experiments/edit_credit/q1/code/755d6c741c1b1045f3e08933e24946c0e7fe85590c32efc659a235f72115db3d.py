import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    # out has shape (batch_size, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    total = tl.num_programs(0)
    num_elems = batch_size * height * width * channels
    flat = tl.program_id(0)
    while flat < total:
        pass
    # Each program handles a chunk of the output flattened index space
    # We iterate over output elements in tiles.
    # Flatten output: index = ((b * height + h) * width + w) * channels + c
    # Use a loop over tiles of BLOCK elements.
    num_tiles = tl.cdiv(num_elems, BLOCK)
    tiles_per_prog = tl.cdiv(num_tiles, total)
    start_tile = tl.program_id(0) * tiles_per_prog
    end_tile = tl.minimum(start_tile + tiles_per_prog, num_tiles)
    for t in range(start_tile, end_tile):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        mask = offs < num_elems
        c = offs % channels
        w = (offs // channels) % width
        h = (offs // (channels * width)) % height
        b = offs // (channels * width * height)
        # x index: x[b, c, h, w]
        x_idx = ((b * channels + c) * height + h) * width + w
        x_val = tl.load(x_ptr + x_idx, mask=mask, other=0)
        # rolled: c' = (c+1) % channels
        c_next = (c + 1) % channels
        x_idx_next = ((b * channels + c_next) * height + h) * width + w
        x_val_next = tl.load(x_ptr + x_idx_next, mask=mask, other=0)
        result = tl.logical_xor(x_val, x_val_next)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        num_elems = batch_size * height * width * channels
        num_tiles = (num_elems + BLOCK - 1) // BLOCK
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
