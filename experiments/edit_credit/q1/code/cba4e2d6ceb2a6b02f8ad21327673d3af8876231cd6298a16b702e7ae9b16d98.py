import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_eval_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    num_features, seq_length, batch_size, eps,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    total_features = num_features
    # each program handles a subset of features
    # total elements = batch_size * num_features * seq_length
    # we split work across programs by feature
    # each program handles features: pid, pid + total_programs, ...
    for feat in range(pid, total_features, total_programs):
        mean = tl.load(running_mean_ptr + feat)
        var = tl.load(running_var_ptr + feat)
        w = tl.load(weight_ptr + feat)
        b = tl.load(bias_ptr + feat)
        inv_std = 1.0 / tl.sqrt(var + eps)
        for bidx in range(batch_size):
            base = bidx * num_features * seq_length + feat * seq_length
            for s0 in range(0, seq_length, BLOCK_S):
                s_off = s0 + tl.arange(0, BLOCK_S)
                mask = s_off < seq_length
                vals = tl.load(x_ptr + base + s_off, mask=mask)
                normed = (vals - mean) * inv_std * w + b
                result = tl.minimum(tl.maximum(normed, -1.0), 1.0)
                tl.store(out_ptr + base + s_off, result, mask=mask)


@triton.jit
def _bn1d_train_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    num_features, seq_length, batch_size, eps, momentum,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    total_features = num_features
    for feat in range(pid, total_features, total_programs):
        total = batch_size * seq_length
        s_sum = 0.0
        s_sq = 0.0
        for bidx in range(batch_size):
            base = bidx * num_features * seq_length + feat * seq_length
            for s0 in range(0, seq_length, BLOCK_S):
                s_off = s0 + tl.arange(0, BLOCK_S)
                mask = s_off < seq_length
                vals = tl.load(x_ptr + base + s_off, mask=mask, other=0.0)
                s_sum += tl.sum(vals)
                s_sq += tl.sum(vals * vals)
        mean = s_sum / total
        var = s_sq / total - mean * mean
        inv_std = 1.0 / tl.sqrt(var + eps)
        w = tl.load(weight_ptr + feat)
        b = tl.load(bias_ptr + feat)
        rm = tl.load(running_mean_ptr + feat)
        rv = tl.load(running_var_ptr + feat)
        new_rm = (1.0 - momentum) * rm + momentum * mean
        new_rv = (1.0 - momentum) * rv + momentum * var
        tl.store(running_mean_ptr + feat, new_rm)
        tl.store(running_var_ptr + feat, new_rv)
        for bidx in range(batch_size):
            base = bidx * num_features * seq_length + feat * seq_length
            for s0 in range(0, seq_length, BLOCK_S):
                s_off = s0 + tl.arange(0, BLOCK_S)
                mask = s_off < seq_length
                vals = tl.load(x_ptr + base + s_off, mask=mask)
                normed = (vals - mean) * inv_std * w + b
                result = tl.minimum(tl.maximum(normed, -1.0), 1.0)
                tl.store(out_ptr + base + s_off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )

    def forward(self, x):
        out = torch.empty_like(x)
        num_features = x.shape[1]
        seq_length = x.shape[2]
        batch_size = x.shape[0]
        eps = self.batchnorm.eps
        weight = self.batchnorm.weight
        bias = self.batchnorm.bias
        running_mean = self.batchnorm.running_mean
        running_var = self.batchnorm.running_var
        BLOCK_S = 256
        grid = (256,)
        if self.training:
            momentum = self.batchnorm.momentum
            _bn1d_train_hardtanh_kernel[grid](
                x, weight, bias, running_mean, running_var, out,
                num_features, seq_length, batch_size, eps, momentum, BLOCK_S=BLOCK_S
            )
        else:
            _bn1d_eval_hardtanh_kernel[grid](
                x, weight, bias, running_mean, running_var, out,
                num_features, seq_length, batch_size, eps, BLOCK_S=BLOCK_S
            )
        return out
