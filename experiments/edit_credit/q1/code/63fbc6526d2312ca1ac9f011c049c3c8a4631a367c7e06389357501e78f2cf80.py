import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(x_ptr, out_ptr, num_channels, height, width, eps):
    # Each program handles one (batch, channel) slice of size height*width
    pid = tl.program_id(0)
    batch = pid // num_channels
    channel = pid % num_channels

    # offset into the (batch, channel) slice
    base = pid * height * width
    # load the height*width block, square it
    offs = tl.arange(0, height * width)
    x = tl.load(x_ptr + base + offs)
    x = x * x

    # layer norm over the whole height*width block
    mean = tl.sum(x) / (height * width)
    diff = x - mean
    var = tl.sum(diff * diff) / (height * width)
    inv = 1.0 / tl.sqrt(var + eps)
    y = diff * inv

    tl.store(out_ptr + base + offs, y)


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
        out = torch.empty_like(x)
        grid = (batch * self.num_channels,)
        _square_layernorm_kernel[grid](
            x, out, self.num_channels, height, width, self.eps,
        )
        return out
