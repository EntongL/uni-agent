import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_transpose_kernel(
    x1_ptr, x2_ptr, out_ptr,
    BS, D1, D2,
    BLOCK_BS: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    # Each program handles a tile of the output.
    # Output shape: (D1+D2, BS)
    # out[i, j]: if i < D1 -> x1[j, i], else x2[j, i - D1]
    pid_col = tl.program_id(0)  # tile along BS (columns of output)
    pid_row = tl.program_id(1)  # tile along D1+D2 (rows of output)

    col_offsets = pid_col * BLOCK_BS + tl.arange(0, BLOCK_BS)
    row_offsets = pid_row * BLOCK_COL + tl.arange(0, BLOCK_COL)

    # Mask for valid columns (BS) and rows (D1+D2)
    col_mask = col_offsets < BS
    row_mask = row_offsets < (D1 + D2)

    # For each (row, col) in the tile:
    # row = i, col = j
    # if i < D1: value = x1[j, i]
    # else: value = x2[j, i - D1]

    # Build 2D index grids
    # rows: BLOCK_COL, cols: BLOCK_BS
    r = row_offsets[:, None]  # (BLOCK_COL, 1)
    c = col_offsets[None, :]  # (1, BLOCK_BS)

    # Case 1: r < D1, read from x1[c, r]
    # x1 shape (BS, D1), so x1_ptr + c*1 + r*D1? No, x1 is (BS, D1) row-major.
    # x1[j, i] is at offset j * D1 + i
    x1_ptrs = x1_ptr + c * D1 + r
    # Case 2: r >= D1, read from x2[c, r - D1]
    # x2 shape (BS, D2), x2[j, i-D1] at offset j * D2 + (i - D1)
    x2_ptrs = x2_ptr + c * D2 + (r - D1)

    in_x1 = (r < D1) & (r_mask[:, None]) & col_mask[None, :]
    in_x2 = (r >= D1) & (r_mask[:, None]) & col_mask[None, :]

    val_x1 = tl.load(x1_ptrs, mask=in_x1, other=0.0)
    val_x2 = tl.load(x2_ptrs, mask=in_x2, other=0.0)

    val = tl.where(in_x1, val_x1, val_x2)

    # Store to out[i, j]: out shape (D1+D2, BS), row-major
    # out[i, j] at offset i * BS + j
    out_ptrs = out_ptr + r * BS + c
    out_mask = r_mask[:, None] & col_mask[None, :]
    tl.store(out_ptrs, val, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        BS, D1 = x1.shape
        D2 = x2.shape[1]
        out_shape = (D1 + D2, BS)
        out = torch.empty(out_shape, dtype=x1.dtype, device=x1.device)

        BLOCK_BS = 32
        BLOCK_COL = 32

        grid = (triton.cdiv(BS, BLOCK_BS), triton.cdiv(D1 + D2, BLOCK_COL))
        _cat_transpose_kernel[grid](
            x1, x2, out,
            BS, D1, D2,
            BLOCK_BS=BLOCK_BS,
            BLOCK_COL=BLOCK_COL,
        )
        return out
