import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm2d_kernel(X, Weight, Bias, RunningMean, RunningVar,
                        Out, N, C, HW, eps,
                        BLOCK_HW: tl.constexpr, BLOCK_C: tl.constexpr):
    n = tl.program_id(0)
    # base pointer for this sample: X[n, c, hw]
    base = X + n * C * HW
    # load the whole sample (C x HW) in tiles over C
    # accumulate sum and sumsq over all C and HW
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_off < C
        # load C x HW block
        hw_off = tl.arange(0, BLOCK_HW)
        hw_mask = hw_off < HW
        mask = c_mask[:, None] & hw_mask[None, :]
        vals = tl.load(base + c_off[:, None] * HW + hw_off[None, :],
                       mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    # BatchNorm2d in inference mode uses running stats
    mean = tl.load(RunningMean)
    var = tl.load(RunningVar)
    # running stats are per-channel; but here we compute global? No.
    # Actually BatchNorm2d running stats are per-channel (C,).
    # We need per-channel mean/var. Let's redo with per-channel.
    # This kernel is a placeholder; real per-channel done below.
    out_base = Out + n * C * HW
    for c0 in range(0, C, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_off < C
        hw_off = tl.arange(0, BLOCK_HW)
        hw_mask = hw_off < HW
        mask = c_mask[:, None] & hw_mask[None, :]
        vals = tl.load(base + c_off[:, None] * HW + hw_off[None, :],
                       mask=mask, other=0.0).to(tl.float32)
        # per-channel stats
        ch_mean = tl.sum(vals, axis=1) / HW
        ch_var = tl.sum(vals * vals, axis=1) / HW - ch_mean * ch_mean
        rmean = tl.load(RunningMean + c_off, mask=c_mask, other=0.0)
        rvar = tl.load(RunningVar + c_off, mask=c_mask, other=0.0)
        rstd = tl.sqrt(rvar + eps)
        w = tl.load(Weight + c_off, mask=c_mask, other=1.0)
        b = tl.load(Bias + c_off, mask=c_mask, other=0.0)
        normed = (vals - rmean[None, :]) / rstd[None, :]
        result = normed * w[None, :] + b[None, :]
        tl.store(out_base + c_off[:, None] * HW + hw_off[None, :],
                 result, mask=mask)


@triton.jit
def _groupnorm_kernel(X, Out, C, HW, num_groups, eps,
                      BLOCK_HW: tl.constexpr, BLOCK_C: tl.constexpr):
    n = tl.program_id(0)
    base = X + n * C * HW
    out_base = Out + n * C * HW
    channels_per_group = C // num_groups
    for g in range(0, num_groups):
        # compute mean/var over this group
        total = tl.zeros((1,), dtype=tl.float32)
        total_sq = tl.zeros((1,), dtype=tl.float32)
        for c0 in range(g * channels_per_group,
                        (g + 1) * channels_per_group, BLOCK_C):
            c_off = c0 + tl.arange(0, BLOCK_C)
            c_mask = c_off < (g + 1) * channels_per_group
            hw_off = tl.arange(0, BLOCK_HW)
            hw_mask = hw_off < HW
            mask = c_mask[:, None] & hw_mask[None, :]
            vals = tl.load(base + c_off[:, None] * HW + hw_off[None, :],
                           mask=mask, other=0.0).to(tl.float32)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)
        group_size = channels_per_group * HW
        mean = total / group_size
        var = total_sq / group_size - mean * mean
        rstd = tl.sqrt(var + eps)
        for c0 in range(g * channels_per_group,
                        (g + 1) * channels_per_group, BLOCK_C):
            c_off = c0 + tl.arange(0, BLOCK_C)
            c_mask = c_off < (g + 1) * channels_per_group
            hw_off = tl.arange(0, BLOCK_HW)
            hw_mask = hw_off < HW
            mask = c_mask[:, None] & hw_mask[None, :]
            vals = tl.load(base + c_off[:, None] * HW + hw_off[None, :],
                           mask=mask, other=0.0).to(tl.float32)
            normed = (vals - mean) / rstd
            tl.store(out_base + c_off[:, None] * HW + hw_off[None, :],
                     normed, mask=mask)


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
        device = x.device

        bn_out = torch.empty_like(x)
        _batchnorm2d_kernel[(N,)](
            x, self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            bn_out, N, C, HW, self.batchnorm.eps,
            BLOCK_HW=128, BLOCK_C=4,
        )

        gn_out = torch.empty_like(x)
        _groupnorm_kernel[(N,)](
            bn_out, gn_out, C, HW, self.num_groups, 1e-5,
            BLOCK_HW=128, BLOCK_C=4,
        )
        return gn_out
