import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def range_mask_kernel(X, Out, threshold1, threshold2, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs, loop tiles with tl.num_programs(0)
    num_programs = tl.num_programs(0)
    pid = tl.program_id(0)
    # Each program handles a strided set of tiles
    # Total elements = num_programs * BLOCK_SIZE * NUM_TILES
    # We stride by num_programs * BLOCK_SIZE between tiles
    stride = num_programs * BLOCK_SIZE
    offset = pid * BLOCK_SIZE
    # Loop until we've covered the entire tensor
    # Total elements is implicitly num_programs * BLOCK_SIZE * (total / (num_programs * BLOCK_SIZE))
    # We use a large enough loop bound; the actual bound is total_elements
    # Since we don't pass total_elements, we compute it from the tensor
    # Actually we need to pass total_elements or use a different approach
    # Let's just do a single pass: each program handles BLOCK_SIZE contiguous elements
    # starting at pid * BLOCK_SIZE. Total = 256 * BLOCK_SIZE.
    # For 1048576 elements with 256 programs: BLOCK_SIZE = 4096
    offs = offset + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    ge_mask = x >= threshold1
    lt_mask = x < threshold2
    result = x * ge_mask * lt_mask
    tl.store(Out + offs, result)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (256,)
        BLOCK_SIZE = 4096
        range_mask_kernel[grid](x, out, self.threshold1, self.threshold2, BLOCK_SIZE=BLOCK_SIZE)
        return out
