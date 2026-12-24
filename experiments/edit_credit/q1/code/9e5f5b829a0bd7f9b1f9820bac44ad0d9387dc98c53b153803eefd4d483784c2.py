import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(x_ptr, clamped_ptr, N, min_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    clamped = tl.maximum(x, min_value)
    tl.store(clamped_ptr + offs, clamped, mask=mask)


@triton.jit
def _count_kernel(clamped_ptr, count_ptr, mask_value, N, BLOCK: tl.constexpr):
    # Single program counts all matching elements
    total = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(clamped_ptr + offs, mask=mask, other=0.0)
        matches = tl.where(x == mask_value, 1, 0)
        total += tl.sum(matches, axis=0)
    tl.store(count_ptr, total)


@triton.jit
def _masked_select_kernel(clamped_ptr, output_ptr, mask_value, N, BLOCK: tl.constexpr):
    # Single program gathers all matching elements into output
    count = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(clamped_ptr + offs, mask=mask, other=0.0)
        is_match = (x == mask_value) & mask
        matches = tl.where(is_match, 1, 0)
        cumsum = tl.cumsum(matches, axis=0)
        out_positions = count + cumsum - 1
        valid = is_match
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

        clamped = torch.empty(N, device=device, dtype=x.dtype)
        output = torch.empty(N, device=device, dtype=x.dtype)
        count_buf = torch.empty(1, device=device, dtype=torch.int32)

        BLOCK = 1024
        grid1 = (triton.cdiv(N, BLOCK),)
        _clamp_kernel[grid1](x, clamped, N, self.min_value, BLOCK=BLOCK)
        _count_kernel[(1,)](clamped, count_buf, self.mask_value, N, BLOCK=BLOCK)
        _masked_select_kernel[(1,)](clamped, output, self.mask_value, N, BLOCK=BLOCK)

        count = count_buf.item()
        return output[:count]
