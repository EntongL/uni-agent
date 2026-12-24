import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    x_ptr, out_ptr, count_ptr,
    min_value, mask_value,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    idx = offset + tl.arange(0, BLOCK_SIZE)
    mask = idx < total_elements

    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    x_clamped = tl.maximum(x, min_value)
    is_match = (x_clamped == mask_value) & mask

    # Use atomic_add on count_ptr to get unique write positions
    # For each matching element, atomically increment and get old value as position
    # tl.atomic_add with a tensor operand returns the old values
    positions = tl.atomic_add(count_ptr, is_match.to(tl.int32), sem='relaxed')
    tl.store(out_ptr + positions, x_clamped, mask=is_match)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total_elements = x.numel()
        out = torch.empty(total_elements, dtype=x.dtype, device=x.device)
        count = torch.zeros(1, dtype=torch.int32, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _clamp_min_masked_select_kernel[grid](
            x, out, count,
            self.min_value, self.mask_value,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        actual_count = count.item()
        result = out[:actual_count]
        return result
