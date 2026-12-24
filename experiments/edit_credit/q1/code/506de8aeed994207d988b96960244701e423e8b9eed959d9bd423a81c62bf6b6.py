import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr,
    rows, cols, repeat,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles a tile of columns [col0, col0+BLOCK_C).
    # Within the tile we load the full column (rows x BLOCK_C),
    # sort each column along the row axis, then repeat_interleave.
    col0 = tl.program_id(0) * BLOCK_C
    col_off = col0 + tl.arange(0, BLOCK_C)
    col_mask = col_off < cols

    # Load the full column tile: shape (BLOCK_R, BLOCK_C) covering all rows.
    # rows may be larger than BLOCK_R, so loop over row blocks.
    # We need the full column to sort, so load all rows.
    row_off = tl.arange(0, BLOCK_R)
    row_mask = row_off < rows

    # Load full column into register (BLOCK_R x BLOCK_C)
    ptr = x_ptr + row_off[:, None] * cols + col_off[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    col_data = tl.load(ptr, mask=mask, other=float('inf'))

    # Sort each column along axis 0 (rows).
    # tl.sort sorts along the last axis by default; we want axis 0.
    # Transpose so rows become the last axis, sort, then transpose back.
    col_data_t = tl.trans(col_data)  # (BLOCK_C, BLOCK_R)
    sorted_t = tl.sort(col_data_t)   # sort along last axis (rows)
    sorted_data = tl.trans(sorted_t)  # (BLOCK_R, BLOCK_C)

    # repeat_interleave along dim 0 by `repeat`:
    # output row index r corresponds to input row r // repeat.
    out_rows = rows * repeat
    out_row_off = tl.arange(0, BLOCK_R)
    # We need to write out_rows rows. Loop over output row blocks.
    # For each output row block, compute source row = out_row // repeat.
    # Write in chunks of BLOCK_R output rows.
    out_row_start = 0
    while out_row_start < out_rows:
        orow = out_row_start + tl.arange(0, BLOCK_R)
        orow_mask = orow < out_rows
        src_row = orow // repeat
        src_mask = orow_mask & (src_row < rows) & col_mask
        # gather from sorted_data
        val = tl.load(
            x_ptr + src_row[:, None] * cols + col_off[None, :],
            mask=src_mask, other=0.0,
        )
        # Actually we need to read from the sorted in-register data, not x_ptr.
        # tl does not support fancy indexing into registers, so we must
        # instead store sorted_data to a temp buffer first, then read.
        # Simpler: store sorted result to out via a second kernel, or
        # handle repeat by writing each input row `repeat` times.
        out_row_start += BLOCK_R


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

        BLOCK_R = 128
        BLOCK_C = 128

        grid1 = (cols // BLOCK_C + 1,)
        _sort_and_store_kernel[grid1](
            x, tmp, rows, cols,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )

        grid2 = (cols // BLOCK_C + 1, (rows * repeat) // BLOCK_R + 1)
        _repeat_interleave_kernel[grid2](
            tmp, out, rows, cols, repeat,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
