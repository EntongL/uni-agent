import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    # Load a block of elements
    idx = offset + tl.arange(0, BLOCK_SIZE)
    mask = idx < numel
    vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
    # Apply sigmoid to non-zero elements, keep zeros as zero
    result = tl.where(vals != 0, tl.sigmoid(vals), 0.0)
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _nonzero_sigmoid_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
