import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_one_hot_kernel(X, Out,
                            total_elems,
                            num_classes,
                            BLOCK_M: tl.constexpr,
                            BLOCK_K: tl.constexpr):
    """Tile-based one-hot encoding kernel.
    Each program processes BLOCK_M rows of the output.
    X is treated as a flat 1D array of class indices.
    Out has shape [total_elems, num_classes] in row-major order.
    """
    pid = tl.program_id(0)
    row_start = pid * BLOCK_M

    # Row indices: [BLOCK_M]
    rows = row_start + tl.arange(0, BLOCK_M)
    row_mask = rows < total_elems

    # Load class indices for this tile: [BLOCK_M]
    cls_idx = tl.load(X + rows, mask=row_mask, other=0)

    # Column indices: [BLOCK_K]
    cols = tl.arange(0, BLOCK_K)
    col_mask = cols < num_classes

    # Build 2D index matrices for pointer arithmetic
    # row_lin: [BLOCK_M] -> need [BLOCK_M, BLOCK_K] via broadcasting
    # We compute linear out index = row * num_classes + col
    # Use outer-product style: rows[:, None] * num_classes + cols[None, :]
    # In Triton, reshape to enable broadcasting:
    rows_col = tl.reshape(rows, (BLOCK_M, 1))       # [BLOCK_M, 1]
    cols_row = tl.reshape(cols, (1, BLOCK_K))       # [1, BLOCK_K]
    row_mask_2d = tl.reshape(row_mask, (BLOCK_M, 1))  # [BLOCK_M, 1]
    col_mask_2d = tl.reshape(col_mask, (1, BLOCK_K))  # [1, BLOCK_K]

    # Linear offset into Out: [BLOCK_M, BLOCK_K]
    lin_off = rows_col * num_classes + cols_row

    # One-hot comparison: cls_idx[m] == cols[k]
    cls_col = tl.reshape(cls_idx, (BLOCK_M, 1))     # [BLOCK_M, 1]
    onehot = (cls_col == cols_row).to(tl.int64)     # [BLOCK_M, BLOCK_K] broadcast

    # Apply boundary masks
    valid_2d = row_mask_2d & col_mask_2d            # [BLOCK_M, BLOCK_K] broadcast
    onehot = tl.where(valid_2d, onehot, tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.int64))

    # Store
    tl.store(Out + lin_off, onehot, mask=valid_2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        num_classes = self.num_classes
        # Total number of class-index elements after reshape to input_shape
        total_elems = 1
        for s in self.input_shape:
            total_elems *= s

        # Output shape: input_shape + (num_classes,)
        out_shape = tuple(self.input_shape) + (num_classes,)
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        # X pointer: x may need reshape but data layout is identical for contiguous tensors
        # Pass x as-is; kernel treats it as flat array of total_elems int32 values
        x_flat_ptr = x  # kernel will index linearly; works if x is contiguous 1D or reshaped view

        BLOCK_M = 32
        BLOCK_K = triton.next_power_of_2(num_classes)
        num_programs = triton.cdiv(total_elems, BLOCK_M)

        _reshape_one_hot_kernel[(num_programs,)](
            x_flat_ptr, out,
            total_elems, num_classes,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
