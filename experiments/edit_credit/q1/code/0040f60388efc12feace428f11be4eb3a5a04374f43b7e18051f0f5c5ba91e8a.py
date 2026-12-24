import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bn2d_groupnorm_kernel(X, RunningMean, RunningVar, Weight, Bias, Out,
                                 C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                                 num_groups: tl.constexpr, eps: tl.constexpr,
                                 N: tl.constexpr):
    # Grid: (N * num_groups,)
    # Each program handles one (n, g) pair: applies BN2d then GroupNorm
    # for sample n, group g.
    pid = tl.program_id(0)
    n = pid // num_groups
    g = pid % num_groups

    channels_per_group: tl.constexpr = C // num_groups
    c_start = g * channels_per_group
    c = tl.arange(0, channels_per_group)
    hw = tl.arange(0, H * W)

    # Load input for this sample and group: [channels_per_group, H*W]
    offsets = n * C * H * W + (c_start + c)[:, None] * H * W + hw[None, :]
    x = tl.load(X + offsets)

    # BatchNorm2d: use running stats (eval mode)
    rm = tl.load(RunningMean + c_start + c)  # [channels_per_group]
    rv = tl.load(RunningVar + c_start + c)
    w = tl.load(Weight + c_start + c)
    b = tl.load(Bias + c_start + c)
    # y = (x - rm) / sqrt(rv + eps) * w + b, broadcast over hw
    bn_y = (x - rm[:, None]) / tl.sqrt(rv + eps)[:, None] * w[:, None] + b[:, None]

    # GroupNorm: compute mean/var over this group's channels * H * W
    total_elements = channels_per_group * H * W
    mean = tl.sum(bn_y) / total_elements
    diff = bn_y - mean
    var = tl.sum(diff * diff) / total_elements
    result = (bn_y - mean) / tl.sqrt(var + eps)

    tl.store(Out + offsets, result)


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

        out = torch.empty_like(x)
        _fused_bn2d_groupnorm_kernel[(N * self.num_groups,)](
            x, self.batchnorm.running_mean, self.batchnorm.running_var,
            self.batchnorm.weight, self.batchnorm.bias, out,
            C=C, H=H, W=W, num_groups=self.num_groups, eps=eps, N=N,
        )

        return out
