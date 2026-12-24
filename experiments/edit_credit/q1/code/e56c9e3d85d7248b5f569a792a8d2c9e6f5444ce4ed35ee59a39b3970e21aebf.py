import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_clamp_masked_select(x_ptr, output_ptr, count_ptr, N, min_value, mask_value, BLOCK: tl.constexpr):
    # Single kernel: clamp, count matches, and gather matching elements
    # Phase 1: clamp and store to a temp region in output (first N elements)
    # Phase 2: count and gather
    # Since N is small (32768), use a single program with looping

    # First, clamp all elements and store temporarily
    # We'll use the output buffer's first N elements as temp storage
    # Then gather matches to the beginning

    # Actually, let's use a two-phase approach within one kernel:
    # Phase 1: compute clamped values, store to output[0:N] as temp
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        clamped = tl.maximum(x, min_value)
        tl.store(output_ptr + offs, clamped, mask=mask)

    # Phase 2: gather matching elements to the front
    count = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(output_ptr + offs, mask=mask, other=0.0)
        is_match = (x == mask_value) & mask
        matches = tl.where(is_match, 1, 0)
        cumsum = tl.cumsum(matches, axis=0)
        out_positions = count + cumsum - 1
        tl.store(output_ptr + out_positions, x, mask=is_match)
        count += tl.sum(matches, axis=0)

    tl.store(count_ptr, count)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        device = x.device

        # output buffer: first N elements used as temp, then gathered to front
        buf = torch.empty(N, device=device, dtype=x.dtype)
        count_buf = torch.empty(1, device=device, dtype=torch.int32)

        BLOCK = 4096
        _fused_clamp_masked_select[(1,)](x, buf, count_buf, N, self.min_value, self.mask_value, BLOCK=BLOCK)

        count = count_buf[0].item()
        return buf[:count]
