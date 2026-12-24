import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_batchnorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_features, scaling_factor,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    # LeakyReLU
    x = tl.where(x > 0, x, x * scaling_factor)
    # BatchNorm1d over the feature axis (in_features) for this row
    mean = tl.sum(x) / in_features
    diff = x - mean
    var = tl.sum(diff * diff) / in_features
    rstd = tl.math.rsqrt(var + 1e-5)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = (diff * rstd) * w + b
    tl.store(out_ptr + row * in_features + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.scaling_factor = scaling_factor
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        BLOCK = 512
        grid = (x.shape[0],)
        _leaky_relu_batchnorm_kernel[grid](
            x, self.weight, self.bias, out,
            self.in_features, self.scaling_factor,
            BLOCK=BLOCK,
        )
        return out
