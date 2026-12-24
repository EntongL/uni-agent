import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr, num_classes, PLANE_SIZE: tl.constexpr):
    batch = tl.program_id(0)
    base = batch * num_classes * PLANE_SIZE

    # Since tanh is monotonic, argmax(tanh(x)) == argmax(x)
    # We need argmax over dim=1 (classes) for each (h,w) position
    # Output: out[batch, h, w, c] = 1 if c == argmax_class else 0

    TILE_COLS: tl.constexpr = 128
    TILE_ROWS: tl.constexpr = 16  # power of 2 >= num_classes(10)

    num_tiles = (PLANE_SIZE + TILE_COLS - 1) // TILE_COLS

    for tile_idx in range(num_tiles):
        col_start = tile_idx * TILE_COLS
        cols = col_start + tl.arange(0, TILE_COLS)
        col_mask = cols < PLANE_SIZE

        rows = tl.arange(0, TILE_ROWS)
        row_mask = rows < num_classes

        # Load (TILE_ROWS, TILE_COLS) block
        offsets = base + rows[:, None] * PLANE_SIZE + cols[None, :]
        mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + offsets, mask=mask, other=float('-inf'))

        # Argmax over classes (dim=0): find which row has the max value
        x_max = tl.max(x, axis=0, keep_dims=True)  # shape (1, TILE_COLS)
        is_max = (x == x_max) & row_mask[:, None]  # shape (TILE_ROWS, TILE_COLS)
        argmax_class = tl.sum(tl.where(is_max, rows[:, None], 0), axis=0)  # shape (TILE_COLS,)

        # Write one_hot: out[batch, idx, c] for idx in cols, c in [0, num_classes)
        out_base = batch * PLANE_SIZE * num_classes
        out_cols = tl.arange(0, TILE_ROWS)
        out_mask_c = out_cols < num_classes
        out_offsets = out_base + cols[:, None] * num_classes + out_cols[None, :]
        out_mask_2d = col_mask[:, None] & out_mask_c[None, :]
        out_vals = tl.where(out_cols[None, :] == argmax_class[:, None], 1, 0)
        tl.store(out_ptr + out_offsets, out_vals, mask=out_mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = self.num_classes
        height, width = x.shape[2], x.shape[3]
        plane_size = height * width
        out = torch.empty((batch_size, height, width, num_classes), device=x.device, dtype=torch.int64)
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes,
            PLANE_SIZE=plane_size,
            num_warps=4,
        )
        return out
