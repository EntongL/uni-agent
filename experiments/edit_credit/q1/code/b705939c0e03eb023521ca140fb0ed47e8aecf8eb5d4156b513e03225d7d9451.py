import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    src_ptr, out_ptr, total_cols, total_rows, repeat_times,
    TILE_COLS: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    cols_blocks = total_cols // TILE_COLS
    total_tiles = total_rows * cols_blocks
    tiles_per_prog = total_tiles // num_progs
    start_tile = tl.program_id(0) * tiles_per_prog
    end_tile = start_tile + tiles_per_prog
    if tl.program_id(0) == num_progs - 1:
        end_tile = total_tiles
    for tile_idx in range(start_tile, end_tile):
        row = tile_idx // cols_blocks
        col_block = tile_idx % cols_blocks
        src_row = row // repeat_times
        row_off = col_block * TILE_COLS
        cols = row_off + tl.arange(0, TILE_COLS)
        vals = tl.load(src_ptr + src_row * total_cols + cols)
        tl.store(out_ptr + row * total_cols + cols, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0] * self.repeat_times
        cols = 1
        for s in x.shape[1:]:
            cols *= s
        out_shape = (rows,) + tuple(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        TILE_COLS = 128
        _repeat_interleave_kernel[(256,)](x, out, cols, rows, self.repeat_times,
                                          TILE_COLS=TILE_COLS)
        return out
