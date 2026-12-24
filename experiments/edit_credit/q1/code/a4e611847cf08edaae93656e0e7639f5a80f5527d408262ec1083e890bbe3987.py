import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_split_stack_kernel(x_ptr, rand_ptr, out_ptr, N, SPLIT: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    split_idx = pid
    total = 0.0
    for r_start in range(0, N, BLOCK_R):
        row_offs = r_start + tl.arange(0, BLOCK_R)
        row_mask = row_offs < N
        for c_start in range(0, SPLIT, BLOCK_C):
            col_offs = c_start + tl.arange(0, BLOCK_C)
            x = tl.load(x_ptr + row_offs[:, None] * (2 * SPLIT) + split_idx * SPLIT + col_offs[None, :],
                        mask=row_mask[:, None], other=0.0)
            r = tl.load(rand_ptr + row_offs[:, None] * (2 * SPLIT) + split_idx * SPLIT + col_offs[None, :],
                        mask=row_mask[:, None], other=0.0)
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
        rand_tensor = torch.rand(N, total_cols, device=x.device, dtype=x.dtype)
        out = torch.empty(num_splits, device=x.device, dtype=torch.float32)
        grid = (num_splits,)
        _smooth_l1_split_stack_kernel[grid](
            x, rand_tensor, out, N, SPLIT=split_size, BLOCK_R=16, BLOCK_C=32,
        )
        return out
