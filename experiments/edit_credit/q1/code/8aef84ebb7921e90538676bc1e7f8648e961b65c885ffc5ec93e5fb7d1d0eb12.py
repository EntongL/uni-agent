import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_store_kernel(
    x_ptr, tmp_ptr,
    rows, cols,
    BLOCK_R: tl.constexpr,
):
    col = tl.program_id(0)
    row_off = tl.arange(0, BLOCK_R)
    row_mask = row_off < rows
    ptr = x_ptr + row_off * cols + col
    col_data = tl.load(ptr, mask=row_mask, other=float('inf'))
    sorted_data = tl.sort(col_data)
    out_ptr = tmp_ptr + row_off * cols + col
    tl.store(out_ptr, sorted_data, mask=row_mask)


@triton.jit
def _repeat_interleave_kernel(
    tmp_ptr, out_ptr,
    rows, cols, repeat,
    BLOCK_R: tl.constexpr,
):
    col = tl.program_id(0)
    row_block = tl.program_id(1)
    out_rows = rows * repeat
    orow = row_block * BLOCK_R + tl.arange(0, BLOCK_R)
    orow_mask = orow < out_rows
    src_row = orow // repeat
    src_mask = orow_mask & (src_row < rows)
    val = tl.load(tmp_ptr + src_row * cols + col, mask=src_mask, other=0.0)
    tl.store(out_ptr + orow * cols + col, val, mask=orow_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        rows, cols = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((rows * repeat, cols), dtype=x.dtype, device=x.device)
        tmp = torch.empty((rows, cols), dtype=x.dtype, device=x.device)

        BLOCK_R = 64
        grid1 = (cols,)
        _sort_and_store_kernel[grid1](
            x, tmp, rows, cols,
            BLOCK_R=BLOCK_R,
        )

        out_rows = rows * repeat
        BLOCK_OUT = 32
        grid2 = (cols, out_rows // BLOCK_OUT)
        _repeat_interleave_kernel[grid2](
            tmp, out, rows, cols, repeat,
            BLOCK_R=BLOCK_OUT,
        )
        return out
