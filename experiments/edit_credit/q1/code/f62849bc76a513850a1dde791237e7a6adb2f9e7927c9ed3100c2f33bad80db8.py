import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leakyrelu_batchnorm_train_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_features,
    negative_slope, eps,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one channel
    channel = tl.program_id(0)
    offs = tl.arange(0, BLOCK_B)
    mask = offs < batch_size
    x = tl.load(x_ptr + offs * in_features + channel, mask=mask, other=0.0)
    x = tl.where(x > 0, x, negative_slope * x)
    mean = tl.sum(x) / batch_size
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered) / batch_size
    x_norm = x_centered / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + channel)
    b = tl.load(bias_ptr + channel)
    out = x_norm * w + b
    tl.store(out_ptr + offs * in_features + channel, out, mask=mask)


@triton.jit
def _leakyrelu_batchnorm_eval_kernel(
    x_ptr, weight_ptr, bias_ptr, rm_ptr, rv_ptr, out_ptr,
    batch_size, in_features,
    negative_slope, eps,
    BLOCK_B: tl.constexpr,
):
    channel = tl.program_id(0)
    offs = tl.arange(0, BLOCK_B)
    mask = offs < batch_size
    x = tl.load(x_ptr + offs * in_features + channel, mask=mask, other=0.0)
    x = tl.where(x > 0, x, negative_slope * x)
    mean = tl.load(rm_ptr + channel)
    var = tl.load(rv_ptr + channel)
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
        negative_slope = self.leavey_relu.negative_slope
        eps = self.batchnorm1d.eps
        weight = self.batchnorm1d.weight
        bias = self.batchnorm1d.bias
        grid = (in_features,)
        if self.batchnorm1d.training:
            _leakyrelu_batchnorm_train_kernel[grid](
                x, weight, bias, out,
                batch_size, in_features,
                negative_slope, eps,
                BLOCK_B=32, BLOCK_C=1,
            )
        else:
            _leakyrelu_batchnorm_eval_kernel[grid](
                x, weight, bias,
                self.batchnorm1d.running_mean, self.batchnorm1d.running_var, out,
                batch_size, in_features,
                negative_slope, eps,
                BLOCK_B=32,
            )
        return out
