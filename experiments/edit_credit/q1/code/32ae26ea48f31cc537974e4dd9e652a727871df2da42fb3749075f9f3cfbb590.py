import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_amax_kernel(x_ptr, out_ptr, num_channels, height, width,
                       BLOCK: tl.constexpr):
    # 2D grid: (batch, pixel_block). Each program handles one batch and a
    # contiguous tile of pixels, reducing over channels.
    batch = tl.program_id(0)
    pblock = tl.program_id(1)
    num_pixels = height * width
    stride_c = num_pixels
    start = pblock * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < num_pixels
    base = batch * num_channels * stride_c + offs
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for c in range(0, num_channels):
        val = tl.load(x_ptr + base + c * stride_c, mask=mask, other=0.0)
        acc = tl.maximum(acc, val)
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + batch * stride_c + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        batch, num_channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        num_pixels = height * width
        num_blocks = (num_pixels + BLOCK - 1) // BLOCK
        grid = (batch, num_blocks)
        _relu_amax_kernel[grid](x, out, num_channels, height, width,
                                BLOCK=BLOCK)
        return out
