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
    # Multi-program: each program handles BLOCK_SIZE elements
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    idx = offset + tl.arange(0, BLOCK_SIZE)
    mask = idx < total_elements

    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    x_clamped = tl.maximum(x, min_value)
    is_match = (x_clamped == mask_value) & mask

    # Count and store
    tile_count = tl.sum(is_match.to(tl.int32), axis=0)
    tl.atomic_add(count_ptr, tile_count)

    # Store clamped values for potential compaction
    tl.store(out_ptr + idx, x_clamped, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total_elements = x.numel()
        BLOCK_SIZE = 4096
        num_programs = triton.cdiv(total_elements, BLOCK_SIZE)

        out_buf = torch.empty(total_elements, dtype=x.dtype, device=x.device)
        count = torch.zeros(1, dtype=torch.int32, device=x.device)

        _clamp_min_masked_select_kernel[(num_programs,)](
            x, out_buf, count,
            self.min_value, self.mask_value,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        actual_count = count.item()
        if actual_count == 0:
            return torch.empty(0, dtype=x.dtype, device=x.device)
        else:
            return out_buf[out_buf == self.mask_value]
