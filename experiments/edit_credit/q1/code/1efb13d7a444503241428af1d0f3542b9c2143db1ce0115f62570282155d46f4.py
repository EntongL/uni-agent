import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, out_ptr, count_ptr, min_value, mask_value, numel, BLOCK: tl.constexpr):
    """Single kernel that clamps, checks mask, and gathers matching elements.
    Uses atomic counter for write positioning."""
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = tl.arange(0, BLOCK) < (numel - offset)
    x = tl.load(x_ptr + offset + tl.arange(0, BLOCK), mask=mask, other=0.0)
    x_clamped = tl.maximum(x, min_value)
    matches = (x_clamped == mask_value)

    # For each matching element, atomically get a write position and store
    # We process elements one by one using a loop over the block
    # This is inefficient but correct for variable-length output
    for i in range(0, BLOCK):
        if i < (numel - offset):
            val = tl.load(x_ptr + offset + i)
            val_clamped = tl.maximum(val, min_value)
            if val_clamped == mask_value:
                pos = tl.atomic_add(count_ptr, 1)
                tl.store(out_ptr + pos, val_clamped)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        numel = x.numel()
        device = x.device
        dtype = x.dtype

        # Pre-allocate output buffer (worst case: all elements match)
        # In practice, for clamp_min(0) and mask_value=-1, this will be empty
        out_buf = torch.empty(numel, dtype=dtype, device=device)
        count = torch.zeros(1, dtype=torch.int32, device=device)

        BLOCK = 256
        grid = (numel + BLOCK - 1) // BLOCK
        _clamp_min_masked_select_kernel[(grid,)](
            x, out_buf, count, self.min_value, self.mask_value, numel,
            BLOCK=BLOCK,
        )

        n_matches = count.item()
        return out_buf[:n_matches]
