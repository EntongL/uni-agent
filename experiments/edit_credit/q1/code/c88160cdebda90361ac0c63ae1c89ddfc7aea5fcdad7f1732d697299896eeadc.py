import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, out_ptr, min_value, mask_value,
                                    numel, BLOCK: tl.constexpr):
    """Fused kernel: clamp_min then masked_select.
    Writes matching elements to out_ptr and returns count via out_ptr[numel] trick.
    We use a separate count pointer."""
    pid = tl.program_id(0)
    offset = pid * BLOCK
    x = tl.load(x_ptr + offset + tl.arange(0, BLOCK),
                mask=offset + tl.arange(0, BLOCK) < numel, other=0.0)
    x_clamped = tl.maximum(x, min_value)
    is_match = (x_clamped == mask_value)

    # For each matching element in this tile, atomically claim a position
    # and store the value
    for i in tl.range(0, BLOCK):
        idx = offset + i
        if idx < numel:
            if is_match[i]:
                pos = tl.atomic_add(out_ptr + numel, 1)
                tl.store(out_ptr + pos, x_clamped[i])


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        numel = x.numel()
        # out_buf has numel+1 size: last element is the atomic counter
        out_buf = torch.zeros(numel + 1, dtype=x.dtype, device=x.device)
        # We need an int counter, but out_buf is float. Use a separate int buffer.
        counter = torch.zeros(1, dtype=torch.int32, device=x.device)

        BLOCK = 1024
        grid = (numel + BLOCK - 1) // BLOCK

        _fused_kernel[(grid,)](
            x, out_buf, counter, self.min_value, self.mask_value, numel,
            BLOCK=BLOCK,
        )

        count = counter.item()
        if count == 0:
            return torch.empty(0, dtype=x.dtype, device=x.device)
        return out_buf[:count]


@triton.jit
def _fused_kernel(x_ptr, out_ptr, counter_ptr, min_value, mask_value,
                  numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    x = tl.load(x_ptr + offset + tl.arange(0, BLOCK),
                mask=offset + tl.arange(0, BLOCK) < numel, other=0.0)
    x_clamped = tl.maximum(x, min_value)

    for i in tl.range(0, BLOCK):
        idx = offset + i
        if idx < numel:
            val = x_clamped[i]
            if val == mask_value:
                pos = tl.atomic_add(counter_ptr, 1)
                tl.store(out_ptr + pos, val)
