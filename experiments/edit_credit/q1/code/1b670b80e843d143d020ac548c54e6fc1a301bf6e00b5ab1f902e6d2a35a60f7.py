import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(x_ptr, out_ptr, hw, eps, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) plane of size hw.
    # Computes square(x) then layer-norm over the plane.
    plane = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < hw
    x = tl.load(x_ptr + plane * hw + offs, mask=mask, other=0.0)
    s = x * x
    mean = tl.sum(s) / hw
    centered = tl.where(mask, s - mean, 0.0)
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
        out = torch.empty_like(x)
        planes = shape[0] * self.num_channels
        BLOCK_HW = triton.next_power_of_2(hw)
        grid = (planes,)
        _square_layernorm_kernel[grid](x, out, hw, self.eps, BLOCK=BLOCK_HW)
        return out.view(shape)
