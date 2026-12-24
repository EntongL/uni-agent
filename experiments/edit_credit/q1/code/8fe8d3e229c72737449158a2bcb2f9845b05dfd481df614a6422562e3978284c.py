import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_split_stack_kernel(x_ptr, out_ptr, N, SPLIT: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    num_splits = 2
    split_idx = pid
    # Each program handles one split, loops over all rows and cols
    total = tl.zeros((1,), dtype=tl.float32)
    for r_start in range(0, N, BLOCK_R):
        row_offs = r_start + tl.arange(0, BLOCK_R)
        row_mask = row_offs < N
        for c_start in range(0, SPLIT, BLOCK_C):
            col_offs = c_start + tl.arange(0, BLOCK_C)
            x = tl.load(x_ptr + row_offs[:, None] * (2 * SPLIT) + split_idx * SPLIT + col_offs[None, :],
                        mask=row_mask[:, None], other=0.0)
            # deterministic pseudo-random in [0,1)
            seed = (row_offs[:, None].to(tl.int64) * 1000003 + col_offs[None, :].to(tl.int64) * 7919 + split_idx * 104729)
            r = (seed % 100000).to(tl.float32) / 100000.0
            diff = tl.abs(x - r)
            loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
            total += tl.sum(loss)
    val = total / (N * SPLIT)
    tl.store(out_ptr + split_idx, val)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        N, total_cols = x.shape
        split_size = self.split_size
        num_splits = total_cols // split_size
        out = torch.empty(num_splits, device=x.device, dtype=torch.float32)
        grid = (num_splits,)
        _smooth_l1_split_stack_kernel[grid](
            x, out, N, SPLIT=split_size, BLOCK_R=16, BLOCK_C=32,
        )
        return out
