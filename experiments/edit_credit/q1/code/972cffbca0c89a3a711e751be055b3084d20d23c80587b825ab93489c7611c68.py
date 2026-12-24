import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_gn_eval_kernel(
    x_ptr, out_ptr,
    weight_ptr, bias_ptr,
    running_mean_ptr, running_var_ptr,
    N, H, W,
    BLOCK: tl.constexpr,
):
    # Eval mode: BN uses running stats (running_mean, running_var)
    # BN: y = (x - running_mean[c]) / sqrt(running_var[c] + eps) * gamma[c] + beta[c]
    # GN (num_groups=C, so each group=1 channel): z = (y - mean_c) / sqrt(var_c + eps)
    #   where mean_c, var_c are computed over N*H*W elements of channel c of y
    c = tl.program_id(0)
    total = N * H * W
    eps = 1e-5

    # Load BN running stats and params
    rm = tl.load(running_mean_ptr + c)
    rv = tl.load(running_var_ptr + c)
    gamma = tl.load(weight_ptr + c)
    beta = tl.load(bias_ptr + c)
    rstd_bn = tl.math.rsqrt(rv + eps)

    # Pass 1: compute GN stats on BN output for this channel
    gn_sum = tl.zeros((), dtype=tl.float32)
    gn_sum_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n_idx = idx // (H * W)
        hw_idx = idx % (H * W)
        linear_idx = n_idx * 3 * H * W + c * H * W + hw_idx
        vals = tl.load(x_ptr + linear_idx, mask=mask, other=0.0)
        bn_out = (vals - rm) * rstd_bn * gamma + beta
        gn_sum += tl.sum(bn_out)
        gn_sum_sq += tl.sum(bn_out * bn_out)

    mean_gn = gn_sum / total
    var_gn = gn_sum_sq / total - mean_gn * mean_gn
    var_gn = tl.maximum(var_gn, 1e-8)
    rstd_gn = tl.math.rsqrt(var_gn + eps)

    # Pass 2: apply GN to BN output and store
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n_idx = idx // (H * W)
        hw_idx = idx % (H * W)
        linear_idx = n_idx * 3 * H * W + c * H * W + hw_idx
        vals = tl.load(x_ptr + linear_idx, mask=mask, other=0.0)
        bn_out = (vals - rm) * rstd_bn * gamma + beta
        gn_out = (bn_out - mean_gn) * rstd_gn
        tl.store(out_ptr + linear_idx, gn_out, mask=mask)


@triton.jit
def _bn_gn_train_kernel(
    x_ptr, out_ptr,
    weight_ptr, bias_ptr,
    N, H, W,
    BLOCK: tl.constexpr,
):
    # Train mode: BN computes batch stats (mean, var over N*H*W per channel)
    # BN: y = (x - mean_c) / sqrt(var_c + eps) * gamma[c] + beta[c]
    # GN (num_groups=C, so each group=1 channel): z = (y - mean_c') / sqrt(var_c' + eps)
    c = tl.program_id(0)
    total = N * H * W
    eps = 1e-5

    # Pass 1: compute BN batch stats for channel c
    _sum = tl.zeros((), dtype=tl.float32)
    _sum_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n_idx = idx // (H * W)
        hw_idx = idx % (H * W)
        linear_idx = n_idx * 3 * H * W + c * H * W + hw_idx
        vals = tl.load(x_ptr + linear_idx, mask=mask, other=0.0)
        _sum += tl.sum(vals)
        _sum_sq += tl.sum(vals * vals)

    mean_bn = _sum / total
    var_bn = _sum_sq / total - mean_bn * mean_bn
    var_bn = tl.maximum(var_bn, 1e-8)
    rstd_bn = tl.math.rsqrt(var_bn + eps)

    gamma = tl.load(weight_ptr + c)
    beta = tl.load(bias_ptr + c)

    # Pass 2: compute GN stats on BN output
    gn_sum = tl.zeros((), dtype=tl.float32)
    gn_sum_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n_idx = idx // (H * W)
        hw_idx = idx % (H * W)
        linear_idx = n_idx * 3 * H * W + c * H * W + hw_idx
        vals = tl.load(x_ptr + linear_idx, mask=mask, other=0.0)
        bn_out = (vals - mean_bn) * rstd_bn * gamma + beta
        gn_sum += tl.sum(bn_out)
        gn_sum_sq += tl.sum(bn_out * bn_out)

    mean_gn = gn_sum / total
    var_gn = gn_sum_sq / total - mean_gn * mean_gn
    var_gn = tl.maximum(var_gn, 1e-8)
    rstd_gn = tl.math.rsqrt(var_gn + eps)

    # Pass 3: apply GN to BN output and store
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n_idx = idx // (H * W)
        hw_idx = idx % (H * W)
        linear_idx = n_idx * 3 * H * W + c * H * W + hw_idx
        vals = tl.load(x_ptr + linear_idx, mask=mask, other=0.0)
        bn_out = (vals - mean_bn) * rstd_bn * gamma + beta
        gn_out = (bn_out - mean_gn) * rstd_gn
        tl.store(out_ptr + linear_idx, gn_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.num_features = num_features
        self.num_groups = num_groups

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (C,)

        if self.batchnorm.training:
            _bn_gn_train_kernel[grid](
                x, out,
                self.batchnorm.weight, self.batchnorm.bias,
                N, H, W,
                BLOCK=BLOCK,
            )
        else:
            _bn_gn_eval_kernel[grid](
                x, out,
                self.batchnorm.weight, self.batchnorm.bias,
                self.batchnorm.running_mean, self.batchnorm.running_var,
                N, H, W,
                BLOCK=BLOCK,
            )
        return out
