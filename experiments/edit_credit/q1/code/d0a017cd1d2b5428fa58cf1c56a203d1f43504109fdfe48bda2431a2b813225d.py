import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leakyrelu_batchnorm_kernel(
    x_ptr, out_ptr,
    mean_ptr, var_ptr, weight_ptr, bias_ptr,
    batch_size, in_features,
    negative_slope, eps,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles a block of channels
    pid = tl.program_id(0)
    num_channels_per_block = BLOCK_SIZE
    channel_start = pid * num_channels_per_block
    channel_offs = channel_start + tl.arange(0, num_channels_per_block)
    channel_mask = channel_offs < in_features

    # Load mean, var, weight, bias for these channels
    mean = tl.load(mean_ptr + channel_offs, mask=channel_mask, other=0.0)
    var = tl.load(var_ptr + channel_offs, mask=channel_mask, other=1.0)
    weight = tl.load(weight_ptr + channel_offs, mask=channel_mask, other=1.0)
    bias = tl.load(bias_ptr + channel_offs, mask=channel_mask, other=0.0)

    # Process each batch element
    for b in range(batch_size):
        x = tl.load(x_ptr + b * in_features + channel_offs, mask=channel_mask, other=0.0)
        x = tl.where(x > 0, x, negative_slope * x)
        x_norm = (x - mean) / tl.sqrt(var + eps)
        out = x_norm * weight + bias
        tl.store(out_ptr + b * in_features + channel_offs, out, mask=channel_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super(ModelNew, self).__init__()
        self.leavey_relu = nn.LeakyReLU(negative_slope=scaling_factor, inplace=False)
        self.batchnorm1d = nn.BatchNorm1d(in_features, affine=affine)

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, in_features = x.shape
        negative_slope = self.leavey_relu.negative_slope
        eps = self.batchnorm1d.eps

        # Compute mean and var based on training/eval mode
        if self.batchnorm1d.training:
            # Training mode: compute from batch
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
        else:
            # Eval mode: use running stats
            mean = self.batchnorm1d.running_mean
            var = self.batchnorm1d.running_var

        weight = self.batchnorm1d.weight
        bias = self.batchnorm1d.bias

        # Launch kernel: one program per block of channels
        BLOCK_SIZE = 128
        num_blocks = (in_features + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (num_blocks,)
        _leakyrelu_batchnorm_kernel[grid](
            x, out,
            mean, var, weight, bias,
            batch_size, in_features,
            negative_slope, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
