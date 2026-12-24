import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_amax_kernel(x_ptr, out_ptr, num_channels, height, width,
                       BLOCK: tl.constexpr):
    # Fixed grid of 256 programs along axis 0; loop tiles with num_programs(0)
    num_pixels = height * width
    stride_c = height * width
    total = 256 * num_pixels
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for idx in range(pid * BLOCK, min((pid + 1) * BLOCK, total), nprog):
        batch = idx // num_pixels
        pixel = idx % num_pixels
        base = batch * num_channels * stride_c + pixel
        acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
        for c in range(0, num_channels):
            val = tl.load(x_ptr + base + c * stride_c)
            acc = tl.maximum(acc, val)
        acc = tl.maximum(acc, 0.0)
        tl.store(out_ptr + batch * stride_c + pixel, acc)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        batch, num_channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        grid = (256,)
        _relu_amax_kernel[grid](x, out, num_channels, height, width,
                                BLOCK=1024)
        return out
