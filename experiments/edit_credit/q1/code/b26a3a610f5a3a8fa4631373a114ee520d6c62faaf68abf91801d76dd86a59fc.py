import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_hardtanh_kernel(
    x_ptr, out_ptr,
    running_mean_ptr, running_var_ptr, weight_ptr, bias_ptr,
    num_spatial, num_channels,
    eps, alpha,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (channel, spatial-tile) pair.
    # Layout: pid -> (channel, spatial_block)
    spatial_blocks = tl.cdiv(num_spatial, BLOCK)
    channel = pid // spatial_blocks
    spatial_block = pid % spatial_blocks

    # Compute mean and var over the whole channel (all spatial dims).
    # We need the full channel sum; loop over all spatial elements for this channel.
    channel_base = channel * num_spatial
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, num_spatial, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < num_spatial
        vals = tl.load(x_ptr + channel_base + idx, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    n = num_spatial.to(tl.float32)
    mean = total / n
    var = total_sq / n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var + eps)

    # Load per-channel affine params
    w = tl.load(weight_ptr + channel)
    b = tl.load(bias_ptr + channel)

    # Now compute output for this spatial tile
    tile_start = spatial_block * BLOCK
    for off in range(0, num_spatial, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < num_spatial
        if (idx[0] >= tile_start) & (idx[0] < tile_start + BLOCK):
            vals = tl.load(x_ptr + channel_base + idx, mask=mask, other=0.0)
            normed = (vals - mean) / std
            y = normed * w + b
            y = tl.minimum(tl.maximum(y, -alpha), alpha)
            tl.store(out_ptr + channel_base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.alpha = alpha
        # Initialize running stats like BatchNorm2d (mean=0, var=1)
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_parameter('weight', torch.ones(num_features))
        self.register_parameter('bias', torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        num_channels = x.shape[1]
        num_spatial = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        BLOCK = 1024
        spatial_blocks = (num_spatial + BLOCK - 1) // BLOCK
        grid = (num_channels * spatial_blocks,)
        _bn_hardtanh_kernel[grid](
            x, out,
            self.running_mean, self.running_var, self.weight, self.bias,
            num_spatial, num_channels,
            self.eps, self.alpha,
            BLOCK=BLOCK,
        )
        return out
