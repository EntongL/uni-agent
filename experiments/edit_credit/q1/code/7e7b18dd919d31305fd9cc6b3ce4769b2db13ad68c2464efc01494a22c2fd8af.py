import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(x_ptr, out_ptr, num_channels, HW, eps,
                             BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) slice of size HW
    pid = tl.program_id(0)
    base = pid * HW
    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    x = x * x

    mean = tl.sum(x) / HW
    diff = x - mean
    var = tl.sum(diff * diff) / HW
    inv = 1.0 / tl.sqrt(var + eps)
    y = diff * inv

    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, eps, layer_norm_shape):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.layer_norm_shape = layer_norm_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch = shape[0]
        height, width = self.layer_norm_shape
        hw = height * width
        out = torch.empty_like(x)
        grid = (batch * self.num_channels,)
        _square_layernorm_kernel[grid](
            x, out, self.num_channels, hw, self.eps,
            BLOCK=triton.next_power_of_2(hw),
        )
        return out
