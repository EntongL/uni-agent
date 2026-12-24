import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _compute_batch_stats_kernel(X, ChannelMean, ChannelVar, N, C, HW,
                                BLOCK_HW: tl.constexpr):
    c = tl.program_id(0)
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
    tl.store(ChannelMean + c, mean)
    tl.store(ChannelVar + c, var)


@triton.jit
def _apply_bn_gn_kernel(X, BnWeight, BnBias, ChannelMean, ChannelVar,
                        Out, N, C, HW, bn_eps, gn_eps, num_groups,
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
            x_val = tl.load(base + c * HW + hw_off,
                            mask=hw_mask, other=0.0).to(tl.float32)
            ch_mean = tl.load(ChannelMean + c)
            ch_var = tl.load(ChannelVar + c)
            ch_rstd = tl.sqrt(ch_var + bn_eps)
            w = tl.load(BnWeight + c)
            b = tl.load(BnBias + c)
            bn_val = (x_val - ch_mean) / ch_rstd * w + b
            total += tl.sum(bn_val)
            total_sq += tl.sum(bn_val * bn_val)
        group_size = channels_per_group * HW
        gn_mean = total / group_size
        gn_var = total_sq / group_size - gn_mean * gn_mean
        gn_rstd = tl.sqrt(gn_var + gn_eps)
        for c in range(g * channels_per_group, (g + 1) * channels_per_group):
            hw_off = tl.arange(0, BLOCK_HW)
            hw_mask = hw_off < HW
            x_val = tl.load(base + c * HW + hw_off,
                            mask=hw_mask, other=0.0).to(tl.float32)
            ch_mean = tl.load(ChannelMean + c)
            ch_var = tl.load(ChannelVar + c)
            ch_rstd = tl.sqrt(ch_var + bn_eps)
            w = tl.load(BnWeight + c)
            b = tl.load(BnBias + c)
            bn_val = (x_val - ch_mean) / ch_rstd * w + b
            gn_val = (bn_val - gn_mean) / gn_rstd
            tl.store(out_base + c * HW + hw_off, gn_val, mask=hw_mask)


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

        out = torch.empty_like(x)
        ch_mean = torch.empty(C, device=device, dtype=torch.float32)
        ch_var = torch.empty(C, device=device, dtype=torch.float32)

        _compute_batch_stats_kernel[(C,)](
            x, ch_mean, ch_var, N, C, HW,
            BLOCK_HW=128,
        )
        _apply_bn_gn_kernel[(N,)](
            x, self.batchnorm.weight, self.batchnorm.bias,
            ch_mean, ch_var,
            out, N, C, HW, self.batchnorm.eps, 1e-5, self.num_groups,
            BLOCK_HW=128,
        )
        return out
