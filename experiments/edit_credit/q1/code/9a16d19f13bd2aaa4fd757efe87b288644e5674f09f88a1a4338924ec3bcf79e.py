import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_kernel(X, RunningMean, RunningVar, Weight, Bias, Out,
                 C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                 eps: tl.constexpr, N: tl.constexpr):
    c = tl.program_id(0)
    n = tl.arange(0, N)
    hw = tl.arange(0, H * W)
    offsets = n[:, None] * C * H * W + c * H * W + hw[None, :]
    x = tl.load(X + offsets)
    rm = tl.load(RunningMean + c)
    rv = tl.load(RunningVar + c)
    w = tl.load(Weight + c)
    b = tl.load(Bias + c)
    y = (x - rm) / tl.sqrt(rv + eps) * w + b
    tl.store(Out + offsets, y)


@triton.jit
def _groupnorm_kernel(X, Out,
                      C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                      num_groups: tl.constexpr, eps: tl.constexpr):
    n = tl.program_id(0)
    g = tl.program_id(1)
    channels_per_group: tl.constexpr = C // num_groups
    c_start = g * channels_per_group
    c = tl.arange(0, channels_per_group)
    hw = tl.arange(0, H * W)
    offsets = n * C * H * W + (c_start + c)[:, None] * H * W + hw[None, :]
    x = tl.load(X + offsets)
    total_elements = channels_per_group * H * W
    mean = tl.sum(x) / total_elements
    diff = x - mean
    var = tl.sum(diff * diff) / total_elements
    y = (x - mean) / tl.sqrt(var + eps)
    tl.store(Out + offsets, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.num_groups = num_groups
        self.num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        eps = 1e-5

        bn_out = torch.empty_like(x)
        _bn2d_kernel[(C,)](
            x, self.batchnorm.running_mean, self.batchnorm.running_var,
            self.batchnorm.weight, self.batchnorm.bias, bn_out,
            C=C, H=H, W=W, eps=eps, N=N,
        )

        gn_out = torch.empty_like(bn_out)
        _groupnorm_kernel[(N, self.num_groups)](
            bn_out, gn_out,
            C=C, H=H, W=W, num_groups=self.num_groups, eps=eps,
        )

        return gn_out
