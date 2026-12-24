import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, rows, cols,
                               BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    tiles_per_row = tl.cdiv(cols, BLOCK_C)
    tile_row = pid // tiles_per_row
    tile_col = pid % tiles_per_row

    r0 = tile_row * BLOCK_R
    c0 = tile_col * BLOCK_C

    r = r0 + tl.arange(0, BLOCK_R)
    c = c0 + tl.arange(0, BLOCK_C)

    r_mask = r < rows
    c_mask = c < cols

    if cols > 1:
        grid_x = -1.0 + 2.0 * (c / (cols - 1))
    else:
        grid_x = tl.zeros((BLOCK_C,), dtype=tl.float32)
    if rows > 1:
        grid_y = -1.0 + 2.0 * (r / (rows - 1))
    else:
        grid_y = tl.zeros((BLOCK_R,), dtype=tl.float32)

    for ch in tl.range(0, 3):
        x_idx = ch * rows * cols + r[:, None] * cols + c[None, :]
        mask = r_mask[:, None] & c_mask[None, :]
        x_val = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
        result = x_val * grid_x[None, :] * grid_y[:, None]
        tl.store(out_ptr + x_idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        rows = self.grid_shape[0]
        cols = self.grid_shape[1]
        out = torch.empty_like(x)
        BLOCK_R = 8
        BLOCK_C = 8
        tiles_per_row = triton.cdiv(cols, BLOCK_C)
        total_tiles = triton.cdiv(rows, BLOCK_R) * tiles_per_row
        grid = (total_tiles,)
        _meshgrid_linspace_kernel[grid](
            x, out, rows, cols,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
