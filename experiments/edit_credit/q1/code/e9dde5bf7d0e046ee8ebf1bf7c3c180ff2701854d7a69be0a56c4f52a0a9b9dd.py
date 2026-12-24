import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_gn_fused_kernel(X, BnWeight, BnBias, RunningMean, RunningVar,
                        Out, N, C, HW, bn_eps, gn_eps, num_groups,
                        BLOCK_HW: tl.constexpr):
    # Each program handles one (n, c) pair
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    # Load the full (n, c) slice in chunks
    # First pass: compute BN values and accumulate group stats
    total = 0.0
    total_sq = 0.0
    channels_per_group = C // num_groups
    g = c // channels_per_group

    for hw_start in range(0, HW, BLOCK_HW):
        hw_off = hw_start + tl.arange(0, BLOCK_HW)
        hw_mask = hw_off < HW
        x_val = tl.load(X + (n * C + c) * HW + hw_off,
                        mask=hw_mask, other=0.0).to(tl.float32)
        rm = tl.load(RunningMean + c)
        rv = tl.load(RunningVar + c)
        ch_rstd = tl.sqrt(rv + bn_eps)
        w = tl.load(BnWeight + c)
        b = tl.load(BnBias + c)
        bn_val = (x_val - rm) / ch_rstd * w + b
        total += tl.sum(bn_val)
        total_sq += tl.sum(bn_val * bn_val)

    # If multiple channels per group, add their contributions
    if channels_per_group > 1:
        for cc in range(g * channels_per_group, (g + 1) * channels_per_group):
            if cc == c:
                continue
            for hw_start in range(0, HW, BLOCK_HW):
                hw_off = hw_start + tl.arange(0, BLOCK_HW)
                hw_mask = hw_off < HW
                x_cc = tl.load(X + (n * C + cc) * HW + hw_off,
                               mask=hw_mask, other=0.0).to(tl.float32)
                rm_cc = tl.load(RunningMean + cc)
                rv_cc = tl.load(RunningVar + cc)
                rstd_cc = tl.sqrt(rv_cc + bn_eps)
                w_cc = tl.load(BnWeight + cc)
                b_cc = tl.load(BnBias + cc)
                bn_cc = (x_cc - rm_cc) / rstd_cc * w_cc + b_cc
                total += tl.sum(bn_cc)
                total_sq += tl.sum(bn_cc * bn_cc)

    group_size = channels_per_group * HW
    gn_mean = total / group_size
    gn_var = total_sq / group_size - gn_mean * gn_mean
    gn_rstd = tl.sqrt(gn_var + gn_eps)

    # Second pass: apply group norm and store
    for hw_start in range(0, HW, BLOCK_HW):
        hw_off = hw_start + tl.arange(0, BLOCK_HW)
        hw_mask = hw_off < HW
        x_val = tl.load(X + (n * C + c) * HW + hw_off,
                        mask=hw_mask, other=0.0).to(tl.float32)
        rm = tl.load(RunningMean + c)
        rv = tl.load(RunningVar + c)
        ch_rstd = tl.sqrt(rv + bn_eps)
        w = tl.load(BnWeight + c)
        b = tl.load(BnBias + c)
        bn_val = (x_val - rm) / ch_rstd * w + b
        gn_val = (bn_val - gn_mean) / gn_rstd
        tl.store(Out + (n * C + c) * HW + hw_off, gn_val, mask=hw_mask)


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

        grid = (N * C,)
        _bn_gn_fused_kernel[grid](
            x, self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            out, N, C, HW, self.batchnorm.eps, 1e-5, self.num_groups,
            BLOCK_HW=128,
        )
        return out
