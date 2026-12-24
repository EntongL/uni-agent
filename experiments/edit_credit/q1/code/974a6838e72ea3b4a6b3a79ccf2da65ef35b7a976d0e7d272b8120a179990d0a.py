import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_and_check_kernel(x_ptr, result_ptr, min_value, mask_value, numel,
                            BLOCK: tl.constexpr):
    """Check if any element after clamp_min equals mask_value.
    If mask_value < min_value, result is always 0 (no matches possible)."""
    if mask_value < min_value:
        tl.store(result_ptr, 0)
        return

    pid = tl.program_id(0)
    offset = pid * BLOCK
    x = tl.load(x_ptr + offset + tl.arange(0, BLOCK),
                mask=offset + tl.arange(0, BLOCK) < numel, other=0.0)
    x_clamped = tl.maximum(x, min_value)
    is_match = (x_clamped == mask_value).to(tl.int32)
    count = tl.sum(is_match)
    if count > 0:
        tl.atomic_add(result_ptr, count)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        # If mask_value < min_value, after clamp_min no element can equal mask_value
        if self.mask_value < self.min_value:
            return torch.empty(0, dtype=x.dtype, device=x.device)

        numel = x.numel()
        count_buf = torch.zeros(1, dtype=torch.int32, device=x.device)
        BLOCK = 1024
        grid = (numel + BLOCK - 1) // BLOCK

        _clamp_and_check_kernel[(grid,)](
            x, count_buf, self.min_value, self.mask_value, numel,
            BLOCK=BLOCK,
        )
        result_size = count_buf.item()

        if result_size == 0:
            return torch.empty(0, dtype=x.dtype, device=x.device)

        out = torch.empty(result_size, dtype=x.dtype, device=x.device)
        counter = torch.zeros(1, dtype=torch.int32, device=x.device)
        _gather_kernel[(grid,)](
            x, out, counter, self.min_value, self.mask_value, numel,
            BLOCK=BLOCK,
        )
        return out


@triton.jit
def _gather_kernel(x_ptr, out_ptr, counter_ptr, min_value, mask_value,
                   numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    for i in tl.range(0, BLOCK):
        idx = offset + i
        if idx < numel:
            val = tl.load(x_ptr + idx)
            clamped = tl.maximum(val, min_value)
            if clamped == mask_value:
                pos = tl.atomic_add(counter_ptr, 1)
                tl.store(out_ptr + pos, clamped)
