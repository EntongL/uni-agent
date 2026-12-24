import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_store_kernel(
    x_ptr, tmp_ptr,
    rows, cols,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    col0 = tl.program_id(0) * BLOCK_C
    col_off = col0 + tl.arange(0, BLOCK_C)
    col_mask = col_off < cols
    row_off = tl.arange(0, BLOCK_R)
    row_mask = row_off < rows
    ptr = x_ptr + row_off[:, None] * cols + col_off[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    col_data = tl.load(ptr, mask=mask, other=float('inf'))
    col_data_t = tl.trans(col_data)
    sorted_t = tl.sort(col_data_t)
    sorted_data = tl.trans(sorted_t)
    out_ptr = tmp_ptr + row_off[:, None] * cols + col_off[None, :]
    tl.store(out_ptr, sorted_data, mask=mask)


@triton.jit
def _repeat_interleave_kernel(
    tmp_ptr, out_ptr,
    rows, cols, repeat,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    col0 = tl.program_id(0) * BLOCK_C
    col_off = col0 + tl.arange(0, BLOCK_C)
    col_mask = col_off < cols
    out_rows = rows * repeat
    out_row_start = tl.program_id(1) * BLOCK_R
    orow = out_row_start + tl.arange(0, BLOCK_R)
    orow_mask = orow < out_rows
    src_row = orow // repeat
    src_mask = orow_mask & (src_row < rows) & col_mask
    val = tl.load(
        tmp_ptr + src_row[:, None] * cols + col_off[None, :],
        mask=src_mask, other=0.0,
    )
    out_mask = orow_mask[:, None] & col_mask[None, :]
    tl.store(
        out_ptr + orow[:, None] * cols + col_off[None, :],
        val, mask=out_mask,
    )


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
        BLOCK_C = 32

        grid1 = (cols // BLOCK_C,)
        _sort_and_store_kernel[grid1](
            x, tmp, rows, cols,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )

        out_rows = rows * repeat
        grid2 = (cols // BLOCK_C, out_rows // BLOCK_R)
        _repeat_interleave_kernel[grid2](
            tmp, out, rows, cols, repeat,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
