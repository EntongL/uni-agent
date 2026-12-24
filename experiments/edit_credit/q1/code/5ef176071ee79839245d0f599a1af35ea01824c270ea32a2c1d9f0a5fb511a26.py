import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr, weight_ptr, bias_ptr, running_mean_ptr,
    running_var_ptr, out_ptr,
    batch_size, num_features, height, width,
    eps,
    BLOCK: tl.constexpr,
):
    # Flatten the spatial dim: HW elements per (n, c)
    hw = height * width
    # Each program handles a tile of BLOCK contiguous elements in the
    # flattened (N, C, HW) layout. We first need per-(n,c) mean/var.
    # Strategy: two passes. Pass 1 computes mean/var for the (n,c) this
    # program is responsible for. We assign one program per (n, c) pair.
    pid = tl.program_id(0)
    n = pid // num_features
    c = pid % num_features

    # Base offset for this (n, c) slice
    base = (n * num_features + c) * hw

    # Compute mean and var over the HW elements
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for i in range(0, hw, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < hw
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / hw
    var = total_sq / hw - mean * mean
    # Add epsilon for numerical stability (match PyTorch BatchNorm2d)
    rstd = tl.math.rsqrt(var + eps)

    # Load weight and bias for this channel
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    # Normalized and then xor with other
    for i in range(0, hw, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < hw
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        normed = (vals - mean) * rstd * w + b
        # Convert to int, xor, convert back to float
        normed_int = normed.to(tl.int32)
        other_vals = tl.load(other_ptr + base + offs, mask=mask, other=0)
        xor_result = tl.logical_xor(normed_int, other_vals)
        tl.store(out_ptr + base + offs, xor_result.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other_shape = other_shape
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.other = nn.Parameter(torch.randn(other_shape))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_features, height, width = x.shape
        out = torch.empty_like(x)
        grid = (batch_size * num_features,)
        _bn2d_xor_kernel[grid](
            x, self.other, self.weight, self.bias,
            self.running_mean, self.running_var, out,
            batch_size, num_features, height, width,
            self.eps,
            BLOCK=1024,
        )
        return out
