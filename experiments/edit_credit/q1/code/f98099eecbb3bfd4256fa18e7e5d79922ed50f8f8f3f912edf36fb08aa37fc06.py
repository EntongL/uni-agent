import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr, height, width, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * height * width
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    for start in range(0, height * width, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < height * width
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        # argmax: update where val > best, or (val == best and idx < best_idx)
        cond = (vals > best_val) | ((vals == best_val) & (offs < best_idx))
        # need per-element compare; reduce to scalar best
        # compute element-wise new best
        new_val = tl.where(cond, vals, best_val)
        new_idx = tl.where(cond, offs, best_idx)
        # reduce across the block: pick the max val, tie-break smallest idx
        # Use a stable approach: find max val in block
        block_max = tl.max(new_val)
        # among elements equal to block_max, pick smallest idx
        eq = (new_val == block_max)
        # smallest idx where eq
        idx_where_eq = tl.where(eq, offs, height * width)
        block_idx = tl.min(idx_where_eq)
        # combine with running best
        take = (block_max > best_val) | ((block_max == best_val) & (block_idx < best_idx))
        best_val = tl.where(take, block_max, best_val)
        best_idx = tl.where(take, block_idx, best_idx)
    # tanh of argmax index (as float)
    result = tl.math.tanh(best_idx.to(tl.float32))
    tl.store(out_ptr + batch, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (batch, 1, height, width)
        batch = shape[0]
        height = shape[2]
        width = shape[3]
        out = torch.empty((batch, 1, 1, 1), dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = (batch,)
        _argmax_tanh_kernel[grid](x, out, height, width, BLOCK=BLOCK)
        return out
