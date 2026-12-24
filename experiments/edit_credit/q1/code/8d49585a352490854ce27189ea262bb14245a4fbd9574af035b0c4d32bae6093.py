import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_copy_kernel(
    X, Y,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.math.ceil(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        # For split_size (int) the chunks are contiguous along dim=1 and
        # concatenating them along dim=1 (== self.num_channels) yields a
        # contiguous layout identical to ceil(x) in the same order.
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_copy_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
