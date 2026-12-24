import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    # x shape: (batch, 1, H, W) -> treat as (batch, H*W)
    b = tl.program_id(0)
    total = H * W
    base = x_ptr + b * total
    # find argmax over the full row
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        # track max and its index
        is_max = vals > best_val
        # update best_val and best_idx
        new_val = tl.where(is_max, vals, best_val)
        # for ties, keep first (argmax returns first max); vals > best_val is strict
        # but we need elementwise index; use max reduction
        m = tl.max(new_val)
        # Actually simpler: compute max of this block and compare
        block_max = tl.max(vals)
        if block_max > best_val:
            # find index of first occurrence of block_max in this block
            eq = (vals == block_max) & mask
            # index of first true
            first = tl.min(tl.where(eq, offs, total))
            best_val = block_max
            best_idx = first
    # tanh of index (as float)
    result = tl.math.tanh(best_idx.to(tl.float32))
    # out shape: (batch, 1, 1) matching keepdim=True then tanh
    tl.store(out_ptr + b, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        h = x.shape[2]
        w = x.shape[3]
        out = torch.empty((batch, 1, 1), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (batch,)
        _argmax_tanh_kernel[grid](x, out, h, w, BLOCK=BLOCK)
        return out
