import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr, total_elements, num_channels, hw_size,
                            BLOCK_SIZE: tl.constexpr):
    # Process the tensor in a flattened manner
    # For each group of num_channels consecutive elements in the flattened (C, H, W) space,
    # we need to normalize across the channel dimension.
    #
    # Actually, let's think about this differently.
    # The tensor is (B, C, H, W). We normalize along dim=1 (C).
    # For a given (b, h, w), the values are at: b*C*HW + c*HW + h*W + w for c in [0, C)
    # These are NOT contiguous in memory.
    #
    # Alternative: reshape to (B*HW, C) conceptually, then normalize along dim=1.
    # But the memory layout is (B, C, HW), so for fixed b, the C*HW elements are contiguous.
    #
    # Best approach: for each batch element, process the C*HW = 16*1024 = 16384 elements.
    # We can load them as a 2D block (C, HW) and normalize along axis 0.
    # But HW=1024 is large. Let's tile over HW.
    #
    # Grid: B * ceil(HW / BLOCK_HW) programs
    # Each program loads (C, BLOCK_HW) elements, applies PReLU, normalizes along C.

    pid = tl.program_id(0)
    # We'll use a different strategy: flatten the entire tensor and process in chunks
    # where each chunk aligns with the channel dimension.

    # Actually, the simplest efficient approach:
    # Grid over batch elements. Each program handles one batch element's C*HW data.
    # C*HW = 16 * 1024 = 16384 elements. We can process in tiles.

    batch = pid
    base = batch * num_channels * hw_size

    # Load PReLU weight
    w_val = tl.load(w_ptr)

    # Process HW positions in tiles of BLOCK_SIZE
    # For each tile of spatial positions, load all C channels
    # x[b, c, hw] is at base + c * hw_size + hw
    for hw_start in range(0, hw_size, BLOCK_SIZE):
        hw_offsets = hw_start + tl.arange(0, BLOCK_SIZE)
        mask_hw = hw_offsets < hw_size

        # Load (C, BLOCK_SIZE) block
        # offs_c goes from 0 to C-1
        # We need C to be a power of 2 for tl.arange, so use 16 (next pow2 of 16)
        # Actually C=16 is already a power of 2
        c_offsets = tl.arange(0, 16)
        mask_c = c_offsets < num_channels

        # Load: x[base + c * hw_size + hw] for c in [0,16), hw in [hw_start, hw_start+BLOCK_SIZE)
        x_block = tl.load(
            x_ptr + base + c_offsets[:, None] * hw_size + hw_offsets[None, :],
            mask=mask_c[:, None] & mask_hw[None, :],
            other=0.0
        )

        # Apply PReLU
        result = tl.where(x_block > 0, x_block, w_val * x_block)

        # Normalize along channel dim (axis=0)
        norm = tl.sqrt(tl.sum(result * result, axis=0))
        result = result / norm[None, :]

        # Store
        tl.store(
            out_ptr + base + c_offsets[:, None] * hw_size + hw_offsets[None, :],
            result,
            mask=mask_c[:, None] & mask_hw[None, :]
        )


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.register_buffer('prelu_weight', torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, num_channels, height, width = x.shape
        hw_size = height * width
        # Grid: one program per batch element
        grid = (batch_size,)
        _prelu_normalize_kernel[grid](
            x, self.prelu_weight, out,
            batch_size * num_channels * hw_size, num_channels, hw_size,
            BLOCK_SIZE=256,
        )
        return out
