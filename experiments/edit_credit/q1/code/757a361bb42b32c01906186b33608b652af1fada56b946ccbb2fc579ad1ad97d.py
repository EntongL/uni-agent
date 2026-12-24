import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, r_ptr, out_ptr, N, SPLIT: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    total = 0.0
    for r_start in range(0, N, BLOCK_R):
        row_offs = r_start + tl.arange(0, BLOCK_R)
        row_mask = row_offs < N
        for c_start in range(0, SPLIT, BLOCK_C):
            col_offs = c_start + tl.arange(0, BLOCK_C)
            x = tl.load(x_ptr + row_offs[:, None] * SPLIT + col_offs[None, :],
                        mask=row_mask[:, None], other=0.0)
            r = tl.load(r_ptr + row_offs[:, None] * SPLIT + col_offs[None, :],
                        mask=row_mask[:, None], other=0.0)
            diff = tl.abs(x - r)
            loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
            total += tl.sum(loss)
    val = total / (N * SPLIT)
    tl.store(out_ptr, val)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        N, total_cols = x.shape
        split_size = self.split_size
        num_splits = total_cols // split_size
        splits = torch.split(x, split_size, dim=1)
        results = []
        for i, xi in enumerate(splits):
            ri = torch.rand_like(xi)
            out = torch.empty(1, device=x.device, dtype=torch.float32)
            _smooth_l1_kernel[(1,)](
                xi, ri, out, N, SPLIT=split_size, BLOCK_R=16, BLOCK_C=32,
            )
            results.append(out)
        return torch.stack(results)
