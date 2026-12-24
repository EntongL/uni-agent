import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_split_stack_kernel(x_ptr, out_ptr, N, SPLIT, NUM_SPLITS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # pid maps to (split_index, row_block)
    rows_per_block = BLOCK
    num_row_blocks = tl.cdiv(N, rows_per_block)
    split_idx = pid // num_row_blocks
    row_block = pid % num_row_blocks
    row_start = row_block * rows_per_block
    row_offs = row_start + tl.arange(0, rows_per_block)
    row_mask = row_offs < N
    col_offs = tl.arange(0, SPLIT)
    # load xi: shape (rows_per_block, SPLIT)
    x = tl.load(x_ptr + row_offs[:, None] * (2 * SPLIT) + split_idx * SPLIT + col_offs[None, :],
                mask=row_mask[:, None], other=0.0)
    # random_like: deterministic pseudo-random in [0,1)
    seed = (row_offs[:, None].to(tl.int64) * 1000003 + col_offs[None, :].to(tl.int64) * 7919 + split_idx * 104729)
    r = (seed % 100000).to(tl.float32) / 100000.0
    diff = tl.abs(x - r)
    # smooth l1: 0.5 * diff^2 if diff < 1 else diff - 0.5
    loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
    # mean over the split element
    val = tl.sum(loss, axis=0) / (N * SPLIT)
    tl.store(out_ptr + split_idx, val, mask=row_block == 0)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        N, total_cols = x.shape
        split_size = self.split_size
        num_splits = total_cols // split_size
        out = torch.empty(num_splits, device=x.device, dtype=torch.float32)
        BLOCK = 64
        num_row_blocks = (N + BLOCK - 1) // BLOCK
        grid = (num_splits * num_row_blocks,)
        _smooth_l1_split_stack_kernel[grid](
            x, out, N, split_size, num_splits, BLOCK=BLOCK,
        )
        return out
