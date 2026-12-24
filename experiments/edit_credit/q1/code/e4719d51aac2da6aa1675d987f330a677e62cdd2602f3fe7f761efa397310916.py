import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_kernel(X, Y, n_elements, use_sigmoid, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x_val = tl.load(X + offsets, mask=mask)

    if use_sigmoid:
        nonzero_mask = x_val != 0
        sigmoid_val = tl.sigmoid(x_val)
        result = tl.where(nonzero_mask, sigmoid_val, 0.0)
    else:
        result = x_val

    tl.store(Y + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_orig = x
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _nonzero_sigmoid_kernel[grid](x, out, n_elements, self.use_sigmoid, BLOCK_SIZE=BLOCK_SIZE)
        return out
