import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x * x, mask=mask)


@triton.jit
def _layer_norm_kernel(x_ptr, out_ptr, hw, eps, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) plane of size hw.
    plane = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < hw
    x = tl.load(x_ptr + plane * hw + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / hw
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered) / hw
    rstd = tl.math.rsqrt(var + eps)
    y = centered * rstd
    tl.store(out_ptr + plane * hw + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, eps, layer_norm_shape):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.layer_norm_shape = layer_norm_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        hw = self.layer_norm_shape[0] * self.layer_norm_shape[1]
        n_elements = x.numel()

        squared = torch.empty_like(x)
        BLOCK_SQ = 1024
        grid_sq = (triton.cdiv(n_elements, BLOCK_SQ),)
        _square_kernel[grid_sq](x, squared, n_elements, BLOCK=BLOCK_SQ)

        out = torch.empty_like(squared)
        planes = shape[0] * self.num_channels
        BLOCK_HW = triton.next_power_of_2(hw)
        grid_ln = (planes,)
        _layer_norm_kernel[grid_ln](squared, out, hw, self.eps, BLOCK=BLOCK_HW)

        return out.view(shape)
