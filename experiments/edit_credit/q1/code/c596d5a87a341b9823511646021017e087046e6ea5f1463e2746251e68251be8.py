import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leakyrelu_batchnorm_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    in_features,
    negative_slope, eps,
    BLOCK_SIZE: tl.constexpr,
):
    channel = tl.program_id(0)
    batch_size = tl.num_programs(0) // in_features
    # Actually we need batch_size passed in. Let me use a different approach.
    # Each program handles one channel, loading all batch elements.
    # We need to know batch_size. Let's pass it as a parameter.
    pass


@triton.jit
def _leakyrelu_batchnorm_eval_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    batch_size, in_features,
    negative_slope, eps,
    BLOCK_SIZE: tl.constexpr,
):
    channel = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < batch_size
    x = tl.load(x_ptr + offs * in_features + channel, mask=mask, other=0.0)
    x = tl.where(x > 0, x, negative_slope * x)
    mean = tl.load(running_mean_ptr + channel)
    var = tl.load(running_var_ptr + channel)
    x_norm = (x - mean) / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + channel)
    b = tl.load(bias_ptr + channel)
    out = x_norm * w + b
    tl.store(out_ptr + offs * in_features + channel, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super(ModelNew, self).__init__()
        self.leavey_relu = nn.LeakyReLU(negative_slope=scaling_factor, inplace=False)
        self.batchnorm1d = nn.BatchNorm1d(in_features, affine=affine)

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, in_features = x.shape
        weight = self.batchnorm1d.weight
        bias = self.batchnorm1d.bias
        running_mean = self.batchnorm1d.running_mean
        running_var = self.batchnorm1d.running_var
        eps = self.batchnorm1d.eps
        negative_slope = self.leavey_relu.negative_slope
        grid = (in_features,)
        _leakyrelu_batchnorm_eval_kernel[grid](
            x, weight, bias, running_mean, running_var, out,
            batch_size, in_features,
            negative_slope, eps,
            BLOCK_SIZE=32,
        )
        return out
