import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    x_ptr,
    out_ptr,
    seq_len,
    total_rows,
    block_rows: tl.constexpr,
    block_size: tl.constexpr,
):
    # 2D grid: pid0 covers row-blocks, pid1 covers channel-slices.
    # Each program handles (block_rows, block_size) elements. block_size covers
    # the full seq_len so each row's softmax is computed along its own axis.
    # No for-loop; total tile size is kept <= 65535.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    row_start = pid1 * block_rows
    row_offs = row_start + pid0 * block_rows + tl.arange(0, block_rows)
    row_mask = row_offs < total_rows
    col_offs = tl.arange(0, block_size)
    col_mask = col_offs < seq_len

    ptrs = x_ptr + row_offs[:, None] * seq_len + col_offs[None, :]
    x = tl.load(ptrs, mask=row_mask[:, None] & col_mask[None, :], other=float("-inf"))

    # Stable softmax per row: subtract max along the row axis.
    x_max = tl.max(x, axis=1)
    exp = tl.exp(x - x_max[:, None])
    denom = tl.sum(exp, axis=1)
    softmax = exp / denom[:, None]

    # Sum of each softmax row (numerically == 1.0, computed faithfully).
    # Mask out-of-range columns so masked lanes contribute 0 to the sum.
    total = tl.sum(tl.where(col_mask[None, :], softmax, 0.0), axis=1)

    tl.store(out_ptr + row_offs, total, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch = shape[0]
        seq_len = shape[1]
        rest = 1
        for s in shape[2:]:
            rest *= s
        total_rows = batch * rest
        out = torch.empty(batch, rest, dtype=x.dtype, device=x.device)

        block_size = triton.next_power_of_2(seq_len)
        # Keep the total tile (block_rows * block_size) <= 65535 and use a
        # 2D grid so no for-loop is needed.
        block_rows = max(1, 65535 // block_size)
        if total_rows % block_rows == 0:
            grid0 = total_rows // block_rows
            grid1 = 1
        else:
            grid0 = block_rows
            grid1 = (total_rows + block_rows - 1) // block_rows
        _softmax_sum_kernel[(grid0, grid1)](
            x,
            out,
            seq_len,
            total_rows,
            block_rows=block_rows,
            block_size=block_size,
            num_warps=4,
        )
        return out.reshape(shape[0], -1)
