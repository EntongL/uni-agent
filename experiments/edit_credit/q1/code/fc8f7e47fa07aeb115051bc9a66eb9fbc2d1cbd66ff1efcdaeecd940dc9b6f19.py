import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a chunk of elements
    # Use a loop to handle large tensors
    chunk_size = BLOCK_SIZE * 256  # total elements per program
    offset_start = pid * chunk_size
    for i in range(0, chunk_size, BLOCK_SIZE):
        offset = offset_start + i + tl.arange(0, BLOCK_SIZE)
        mask = offset < numel
        x = tl.load(x_ptr + offset, mask=mask, other=0.0)
        # If non-zero, apply sigmoid; if zero, keep zero
        result = tl.where(x != 0, tl.sigmoid(x), 0.0)
        tl.store(out_ptr + offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        BLOCK_SIZE = 4096
        # Fixed grid of 256 programs as instructed
        grid = (256,)
        out = torch.empty_like(x)
        _nonzero_sigmoid_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
