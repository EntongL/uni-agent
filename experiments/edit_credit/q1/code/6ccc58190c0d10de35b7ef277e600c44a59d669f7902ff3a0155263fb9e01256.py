import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_gelu_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    batch_size, num_channels, height, width,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel: compute mean/var over N*H*W, then normalize + GELU
    # Input layout: NCHW
    c = tl.program_id(0)
    hw = height * width
    nhw = batch_size * hw

    # Pass 1: compute mean
    total = 0.0
    for n in range(batch_size):
        base = n * num_channels * hw + c * hw
        for start in range(0, hw, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
            total += tl.sum(vals)
    mean = total / nhw

    # Pass 2: compute variance as mean of (x - mean)^2
    total_dev_sq = 0.0
    for n in range(batch_size):
        base = n * num_channels * hw + c * hw
        for start in range(0, hw, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
            dev = vals - mean
            total_dev_sq += tl.sum(dev * dev)
    var = total_dev_sq / nhw
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    # Pass 3: normalize and apply GELU (tanh approximation)
    for n in range(batch_size):
        base = n * num_channels * hw + c * hw
        for start in range(0, hw, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
            normed = (vals - mean) * inv_std * w + b
            # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            inner = 0.7978845608028654 * (normed + 0.044715 * normed * normed * normed)
            gelu = 0.5 * normed * (1.0 + tl.math.tanh(inner))
            tl.store(out_ptr + base + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        num_channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        grid = (num_channels,)
        _bn_gelu_kernel[grid](
            x, out, self.weight, self.bias,
            batch_size, num_channels, height, width,
            BLOCK=1024,
        )
        return out
