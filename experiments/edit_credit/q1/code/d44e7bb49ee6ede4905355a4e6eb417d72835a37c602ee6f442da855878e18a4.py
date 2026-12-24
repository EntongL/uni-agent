import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_gelu_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    num_channels, height, width,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel: compute mean/var over H*W, then normalize + GELU
    c = tl.program_id(0)
    hw = height * width
    # Compute sum and sum of squares over the channel
    total = 0.0
    total_sq = 0.0
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        vals = tl.load(x_ptr + c * hw + offs, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = total / hw
    var = total_sq / hw - mean * mean
    var = tl.maximum(var, 1e-5)
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        vals = tl.load(x_ptr + c * hw + offs, mask=mask, other=0.0)
        normed = (vals - mean) * inv_std * w + b
        # GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        gelu = 0.5 * normed * (1.0 + tl.math.erf(normed * 0.7071067811865476))
        tl.store(out_ptr + c * hw + offs, gelu, mask=mask)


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
        num_channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        grid = (num_channels,)
        _bn_gelu_kernel[grid](
            x, out, self.weight, self.bias,
            num_channels, height, width,
            BLOCK=1024,
        )
        return out
