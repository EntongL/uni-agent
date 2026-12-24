import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_launcher(X_ptr, USE_SIGMOID_val, TOTAL_val, BLOCK_SIZE_c: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE_c
    offs = block_start + tl.arange(0, BLOCK_SIZE_c)
    xmask = offs < TOTAL_val
    xv = tl.load(X_ptr + offs, mask=xmask)
    nz = xv != 0
    if USE_SIGMOID_val:
        sig = tl.sigmoid(xv)
        out = tl.where(nz, sig, xv)
    else:
        out = xv
    tl.store(X_ptr + offs, out, mask=xmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _nonzero_sigmoid_launcher[grid](x, self.use_sigmoid, total, BLOCK_SIZE_c=BLOCK_SIZE)
        return x
