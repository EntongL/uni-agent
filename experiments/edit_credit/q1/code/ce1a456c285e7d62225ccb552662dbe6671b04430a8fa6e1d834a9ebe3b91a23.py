import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(x_ptr, y_ptr, out_ptr,
                         size_x, size_y,
                         BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i_offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    j_offs = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    i_mask = i_offs < size_x
    j_mask = j_offs < size_y

    # Create 2D index tensors for direct elementwise loading
    # i_2d[i, j] = i_offs[i]  (same for all j)
    # j_2d[i, j] = j_offs[j]  (same for all i)
    # We'll load x[i] and y[j] directly in 2D form

    # Approach: load x_1d (BLOCK_I,) and y_1d (BLOCK_J,)
    # then manually broadcast by loading 2D tiles
    # x_2d[i,j] = x[i_offs[i]] -> load with 2D pointer arithmetic
    # y_2d[i,j] = y[j_offs[j]] -> load with 2D pointer arithmetic

    # Build 2D offsets:
    # x_offset[i,j] = i_offs[i]  -> shape (BLOCK_I, BLOCK_J)
    # y_offset[i,j] = j_offs[j]  -> shape (BLOCK_I, BLOCK_J)

    # In Triton, we can create these via:
    # arange_I = tl.arange(0, BLOCK_I)  # (BLOCK_I,)
    # arange_J = tl.arange(0, BLOCK_J)  # (BLOCK_J,)
    # We need outer product style indexing

    # Simplest: just load 1D and use tl.where or manual expansion
    # Actually let's just do the computation with 1D loads and explicit 2D store

    # Load 1D values
    x_1d = tl.load(x_ptr + i_offs, mask=i_mask, other=0.0)  # (BLOCK_I,)
    y_1d = tl.load(y_ptr + j_offs, mask=j_mask, other=0.0)  # (BLOCK_J,)

    sin_x_1d = tl.sin(x_1d)  # (BLOCK_I,)
    sin_y_1d = tl.sin(y_1d)  # (BLOCK_J,)

    # Now we need result[i,j] = sin_x_1d[i] + sin_y_1d[j]
    # We can iterate over i and j within the block using a loop
    # Or we can use the fact that Triton supports 2D tensors

    # Let's try: create 2D tile by loading x and y with 2D masks
    # x_2d_ptrs = x_ptr + i_offs[:, None] ... but None doesn't work

    # Alternative: use a nested loop approach within the block
    # But that's inefficient. Let's try tl.sum with tricks.

    # Actually, the cleanest Triton approach for outer-product-like ops:
    # Load x as (BLOCK_I, 1) by loading BLOCK_I*1 elements with appropriate strides
    # Load y as (1, BLOCK_J) by loading 1*BLOCK_J elements

    # For x: we want a (BLOCK_I, 1) tensor where element [i,0] = x[i_offs[i]]
    # Pointer: x_ptr + i_offs[i] for row i, col 0
    # We can create a 2D pointer tensor: x_ptr + i_offs_expanded
    # where i_offs_expanded has shape (BLOCK_I, 1)

    # In Triton, tl.arange gives 1D. To make 2D, we can use:
    # base_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)  # (BLOCK_I,)
    # Then for 2D: we need to "expand" this.

    # KEY INSIGHT: In Triton, you can do 2D loads by constructing 2D offset tensors.
    # offset_2d = i_offs[:, tl.arange(0, BLOCK_J) * 0]  # This won't work syntactically

    # Let me try a different tactic: use tl.dot or just accept the 1D+1D approach
    # and do the outer sum via a small inner loop.

    # Actually, simplest correct approach: loop over BLOCK_I rows, for each row
    # add sin_x[i] to all BLOCK_J elements of sin_y
    # But Triton doesn't support scalar indexing into tensors easily.

    # BEST APPROACH: Just load everything as 2D from the start
    # Create 2D grid of (i,j) indices, then load x[i] and y[j] for each (i,j)

    # i_2d[i,j] = pid_i * BLOCK_I + i  (independent of j)
    # j_2d[i,j] = pid_j * BLOCK_J + j  (independent of i)

    # We can create these using:
    # row_idx = tl.arange(0, BLOCK_I)  # (BLOCK_I,)
    # col_idx = tl.arange(0, BLOCK_J)  # (BLOCK_J,)
    # In Triton, multiplying (BLOCK_I,) by (1, BLOCK_J) doesn't auto-broadcast to 2D
    # unless we explicitly create 2D tensors.

    # WORKAROUND: Use the fact that we can create 2D tensors via:
    # tl.arange(0, BLOCK_I * BLOCK_J).reshape(BLOCK_I, BLOCK_J) -- but reshape of arange?

    # Let me just use a flat 2D approach:
    # total = BLOCK_I * BLOCK_J
    # flat_idx = tl.arange(0, total)
    # i_flat = flat_idx // BLOCK_J  # (total,)
    # j_flat = flat_idx % BLOCK_J   # (total,)
    # Then load x[i_offs_base + i_flat] and y[j_offs_base + j_flat]
    # Compute sin and add, then reshape to (BLOCK_I, BLOCK_J) and store

    total_elems = BLOCK_I * BLOCK_J
    flat_idx = tl.arange(0, total_elems)
    i_flat = flat_idx // BLOCK_J  # (total_elems,)
    j_flat = flat_idx % BLOCK_J   # (total_elems,)

    i_global = pid_i * BLOCK_I + i_flat  # (total_elems,)
    j_global = pid_j * BLOCK_J + j_flat  # (total_elems,)

    i_valid = i_global < size_x
    j_valid = j_global < size_y
    valid = i_valid & j_valid

    x_vals = tl.load(x_ptr + i_global, mask=i_valid, other=0.0)  # (total_elems,)
    y_vals = tl.load(y_ptr + j_global, mask=j_valid, other=0.0)  # (total_elems,)

    result_1d = tl.sin(x_vals) + tl.sin(y_vals)  # (total_elems,)

    # Store: output position for flat index f is:
    # row = pid_i * BLOCK_I + f // BLOCK_J
    # col = pid_j * BLOCK_J + f % BLOCK_J
    # linear out idx = row * size_y + col
    out_row = pid_i * BLOCK_I + i_flat
    out_col = pid_j * BLOCK_J + j_flat
    out_linear = out_row * size_y + out_col

    tl.store(out_ptr + out_linear, result_1d, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), dtype=x.dtype, device=x.device)

        BLOCK_I = 16
        BLOCK_J = 64

        grid = (triton.cdiv(size_x, BLOCK_I), triton.cdiv(size_y, BLOCK_J))
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
