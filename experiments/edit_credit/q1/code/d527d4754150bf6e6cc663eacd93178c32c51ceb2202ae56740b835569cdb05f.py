import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_kernel(
    x_ptr,
    y_ptr,
    N,
    use_sigmoid,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    nz = x != 0
    if use_sigmoid:
        val = 1.0 / (1.0 + tl.exp(-x))
        val = 1.0 / (1.0 + tl.exp(-val))
    else:
        val = x
    y = tl.where(nz, val, 0.0)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _nonzero_sigmoid_kernel[grid](x, y, N, self.use_sigmoid, BLOCK_SIZE=BLOCK_SIZE)
        return y
