import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _compute_prefix_kernel(x_ptr, prefix_ptr, min_value, mask_value, total_len, BLOCK_SIZE: tl.constexpr):
    # Compute prefix sum of mask for each block
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_len
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x_clamped = tl.maximum(x, min_value)
    sel = (x_clamped == mask_value).to(tl.int32)
    block_sum = tl.sum(sel)
    tl.store(prefix_ptr + pid, block_sum)


@triton.jit
def _select_kernel(x_ptr, out_ptr, prefix_ptr, num_blocks, min_value, mask_value, total_len, BLOCK_SIZE: tl.constexpr):
    # Each program handles one block, uses prefix sum to determine output offset
    pid = tl.program_id(0)
    # Compute the offset: sum of all previous block sums
    # Load prefix sums for blocks before pid
    prefix_offs = tl.arange(0, 64)
    prefix_mask = prefix_offs < pid
    prefix_vals = tl.load(prefix_ptr + prefix_offs, mask=prefix_mask, other=0)
    offset = tl.sum(prefix_vals)
    # Now process this block
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_len
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x_clamped = tl.maximum(x, min_value)
    sel = (x_clamped == mask_value)
    sel_int = sel.to(tl.int32)
    cumsum = tl.cumsum(sel_int, axis=0)
    out_idx = offset + cumsum - 1
    tl.store(out_ptr + out_idx, x_clamped, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total_len = x.numel()
        device = x.device
        BLOCK_SIZE = 1024
        num_blocks = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        out = torch.empty(total_len, dtype=x.dtype, device=device)
        prefix = torch.zeros(num_blocks, dtype=torch.int32, device=device)
        # Pass 1: compute block sums
        _compute_prefix_kernel[(num_blocks,)](
            x, prefix, self.min_value, self.mask_value, total_len,
            BLOCK_SIZE=BLOCK_SIZE
        )
        # Get total count
        count = prefix.sum().item()
        # Pass 2: write selected elements
        if count > 0:
            _select_kernel[(num_blocks,)](
                x, out, prefix, num_blocks, self.min_value, self.mask_value, total_len,
                BLOCK_SIZE=BLOCK_SIZE
            )
        return out[:count]
