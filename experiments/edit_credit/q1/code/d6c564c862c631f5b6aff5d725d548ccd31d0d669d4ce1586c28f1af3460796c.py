import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    mask_value,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offsets < total_elements

    x = tl.load(x_ptr + block_offsets, mask=block_mask)
    xc = tl.cos(x)
    mask = (xc == mask_value)
    xc = tl.where(mask, 0.0, xc)
    tl.store(out_ptr + block_offsets, xc, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 512
        # Number of blocks needed; use enough programs to cover tensor without min() decoy on grid
        num_blocks = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        # Cap grid programs to a safe value; loop tiles within kernel if tensor were large.
        # Here tensor is small (64x128=8192 -> 16 blocks), so exact grid.
        grid = (num_blocks,)
        _cos_eq_masked_fill_kernel[grid](
            x, out, self.mask_value, total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
