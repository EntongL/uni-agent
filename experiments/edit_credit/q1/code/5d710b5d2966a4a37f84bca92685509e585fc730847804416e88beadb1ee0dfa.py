import torch
import triton
import triton.language as tl


@triton.jit
def _neg_div_kernel(X, OUT, total_elements, divisor, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < total_elements
    x = tl.load(X + block_index, mask=block_mask)
    y = tl.neg(x) / divisor
    tl.store(OUT + block_index, y, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        num_blocks = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _neg_div_kernel[(num_blocks,)](x, out, total_elements, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
