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
    # Single program handles all elements in tiles
    # Uses cumsum within each tile and atomic for cross-tile offset
    pos = tl.zeros((), dtype=tl.int32)

    for start in range(0, total_elements, BLOCK_SIZE):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < total_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        x_clamped = tl.maximum(x, min_value)
        is_match = (x_clamped == mask_value) & mask

        # Get local positions using cumsum
        match_int = is_match.to(tl.int32)
        local_pos = tl.cumsum(match_int, axis=0) - 1  # 0-indexed within matches

        # Store matching elements at global position pos + local_pos
        tl.store(out_ptr + pos + local_pos, x_clamped, mask=is_match)

        # Update global position
        tile_count = tl.sum(match_int, axis=0)
        pos += tile_count

    # Store final count
    tl.store(count_ptr, pos)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total_elements = x.numel()
        BLOCK_SIZE = 4096

        # Allocate worst-case output buffer
        out_buf = torch.empty(total_elements, dtype=x.dtype, device=x.device)
        count = torch.zeros(1, dtype=torch.int32, device=x.device)

        _clamp_min_masked_select_kernel[(1,)](
            x, out_buf, count,
            self.min_value, self.mask_value,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        actual_count = count.item()
        result = out_buf[:actual_count]
        return result
