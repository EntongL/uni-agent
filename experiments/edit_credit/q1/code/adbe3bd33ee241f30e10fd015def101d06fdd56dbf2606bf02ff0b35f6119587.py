import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_kernel(X, OUT, total_elems, use_sigmoid, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    x = tl.load(X + offsets, mask=mask)
    if use_sigmoid:
        nonzero = x != 0
        sig = tl.sigmoid(x)
        res = tl.where(nonzero, sig, x)
    else:
        res = x
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        total_elems = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _nonzero_sigmoid_kernel[grid](x_flat, out, total_elems, self.use_sigmoid, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
