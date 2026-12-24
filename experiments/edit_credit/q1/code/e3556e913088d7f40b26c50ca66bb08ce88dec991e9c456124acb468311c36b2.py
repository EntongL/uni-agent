import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_2d(
    input_ptr, output_ptr,
    total_remaining, repeat_times,
    TILE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_block = tl.program_id(1)
    src_row = row_idx // repeat_times

    col_start = col_block * TILE
    cols = col_start + tl.arange(0, TILE)
    mask = cols < total_remaining

    vals = tl.load(input_ptr + src_row * total_remaining + cols, mask=mask)
    tl.store(output_ptr + row_idx * total_remaining + cols, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x_shape = x.shape
        dim0 = x_shape[0]
        total_remaining = 1
        for s in x_shape[1:]:
            total_remaining *= s
        out_shape = (dim0 * self.repeat_times,) + tuple(x_shape[1:])
        output = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        TILE = 4096
        total_rows = dim0 * self.repeat_times
        col_blocks = (total_remaining + TILE - 1) // TILE
        grid = (total_rows, col_blocks)
        _repeat_interleave_2d[grid](x, output, total_remaining, self.repeat_times, TILE=TILE)
        return output
