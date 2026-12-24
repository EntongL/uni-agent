import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_and_count_kernel(x_ptr, clamped_ptr, count_ptr, N, min_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    clamped = tl.maximum(x, min_value)
    tl.store(clamped_ptr + offs, clamped, mask=mask)
    # count elements equal to mask_value after clamping
    # We'll do this in a separate kernel for clarity


@triton.jit
def _masked_select_kernel(clamped_ptr, output_ptr, mask_value, N, BLOCK: tl.constexpr):
    # Single program handles the entire small tensor
    # Use a loop to process all elements
    count = 0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(clamped_ptr + offs, mask=mask, other=0.0)
        is_match = (x == mask_value)
        # For each matching element, write to output at position count
        # We need to do this element by element or use a scatter approach
        # Since BLOCK is small, we can iterate
        # Actually, let's use a different approach: write all matching elements
        # using a prefix-sum-like approach within the block
        matches = tl.where(is_match, 1, 0)
        # Get the index within the block of each match
        # Use cumulative sum to get positions
        cumsum = tl.cumsum(matches, axis=0)
        # For matching elements, their output position is count + cumsum - 1
        out_positions = count + cumsum - 1
        valid = is_match & mask
        tl.store(output_ptr + out_positions, x, mask=valid)
        count += tl.sum(matches, axis=0)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        device = x.device

        # Allocate clamped buffer and output buffer (max size = N)
        clamped = torch.empty(N, device=device, dtype=x.dtype)
        output = torch.empty(N, device=device, dtype=x.dtype)

        BLOCK = 1024
        # Kernel 1: clamp
        grid1 = (triton.cdiv(N, BLOCK),)
        _clamp_and_count_kernel[grid1](x, clamped, None, N, self.min_value, BLOCK=BLOCK)

        # Kernel 2: masked select (single program since N is small)
        _masked_select_kernel[(1,)](clamped, output, self.mask_value, N, BLOCK=BLOCK)

        # We need to know the actual count to slice the output
        # Count matches: elements in clamped that equal mask_value
        count = torch.sum((clamped == self.mask_value).to(torch.int32)).item()
        return output[:count]
