import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             H, W, num_channels,
                             BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    batch_ch = tl.program_id(2)
    batch = batch_ch // num_channels
    channel = batch_ch % num_channels
    base = ((batch * num_channels + channel) * H + row) * W
    cols = col * BLOCK + tl.arange(0, BLOCK)
    mask = cols < W
    vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
    # PReLU weight: num_parameters=1, single scalar broadcast across channels
    w = tl.load(weight_ptr)
    # PReLU: max(0, x) + w * min(0, x)
    prelu = tl.maximum(0, vals) + w * tl.minimum(0, vals)
    # tril on last two dims: keep where row >= col, else 0
    tril_mask = (cols <= row) & mask
    result = tl.where(tril_mask, prelu, 0.0)
    # bias added everywhere (including above diagonal)
    b = tl.load(bias_ptr + channel)
    result = result + b
    tl.store(out_ptr + base + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels

    def forward(self, x):
        out = torch.empty_like(x)
        H, W = x.shape[-2], x.shape[-1]
        batch = x.shape[0]
        BLOCK = 32
        grid = (H, (W + BLOCK - 1) // BLOCK, batch * self.in_channels)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            H, W, self.in_channels,
            BLOCK=BLOCK,
        )
        return out
