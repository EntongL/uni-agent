import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(
    X, Y,
    total,
    BLOCK_SIZE: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    # Elementwise ceil over the full tensor with identity element mapping.
    pid0 = tl.program_id(0)
    start = pid0 * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.ceil(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        y = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_split_cat_kernel[grid](x, y, total, BLOCK_SIZE=BLOCK_SIZE, NUM_PROGS=1)
        return y
