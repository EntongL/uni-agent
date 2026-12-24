import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm2d_train_kernel(X, Weight, Bias, Out, N, C, HW, eps,
                              BLOCK_HW: tl.constexpr, BLOCK_C: tl.constexpr):
    # Each program handles one channel c, computes mean/var over N*HW
    c = tl.program_id(0)
    # accumulate sum and sumsq over all N and HW for this channel
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for n0 in range(0, N):
        hw_off = tl.arange(0, BLOCK_HW)
        hw_mask = hw_off < HW
        vals = tl.load(X + (n0 * C + c) * HW + hw_off,
                       mask=hw_mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    batch_size = N * HW
    mean = total / batch_size
    var = total_sq / batch_size - mean * mean
    rstd = tl.sqrt(var + eps)
    w = tl.load(Weight + c)
    b = tl.load(Bias + c)
    for n0 in range(0, N):
        hw_off = tl.arange(0, BLOCK_HW)
        hw_mask = hw_off < HW
        vals = tl.load(X + (n0 * C + c) * HW + hw_off,
                       mask=hw_mask, other=0.0).to(tl.float32)
        normed = (vals - mean) / rstd
        result = normed * w + b
        tl.store(Out + (n0 * C + c) * HW + hw_off, result, mask=hw_mask)


@triton.jit
def _groupnorm_kernel(X, Out, C, HW, num_groups, eps,
                      BLOCK_HW: tl.constexpr):
    n = tl.program_id(0)
    base = X + n * C * HW
    out_base = Out + n * C * HW
    channels_per_group = C // num_groups
    for g in range(0, num_groups):
        total = tl.zeros((1,), dtype=tl.float32)
        total_sq = tl.zeros((1,), dtype=tl.float32)
        for c in range(g * channels_per_group, (g + 1) * channels_per_group):
            hw_off = tl.arange(0, BLOCK_HW)
            hw_mask = hw_off < HW
            vals = tl.load(base + c * HW + hw_off,
                           mask=hw_mask, other=0.0).to(tl.float32)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)
        group_size = channels_per_group * HW
        mean = total / group_size
        var = total_sq / group_size - mean * mean
        rstd = tl.sqrt(var + eps)
        for c in range(g * channels_per_group, (g + 1) * channels_per_group):
            hw_off = tl.arange(0, BLOCK_HW)
            hw_mask = hw_off < HW
            vals = tl.load(base + c * HW + hw_off,
                           mask=hw_mask, other=0.0).to(tl.float32)
            normed = (vals - mean) / rstd
            tl.store(out_base + c * HW + hw_off, normed, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.num_groups = num_groups
        self.num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W

        bn_out = torch.empty_like(x)
        _batchnorm2d_train_kernel[(C,)](
            x, self.batchnorm.weight, self.batchnorm.bias,
            bn_out, N, C, HW, self.batchnorm.eps,
            BLOCK_HW=128, BLOCK_C=4,
        )

        gn_out = torch.empty_like(x)
        _groupnorm_kernel[(N,)](
            bn_out, gn_out, C, HW, self.num_groups, 1e-5,
            BLOCK_HW=128,
        )
        return gn_out
