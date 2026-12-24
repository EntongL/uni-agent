import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    num_features, seq_length, batch_size, eps, momentum, is_training,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    # Each program handles one feature
    for feat in range(pid, num_features, total_programs):
        w = tl.load(weight_ptr + feat)
        bval = tl.load(bias_ptr + feat)
        if is_training:
            # Compute batch mean and var for this feature
            total = batch_size * seq_length
            s_sum = 0.0
            s_sq = 0.0
            for bidx in range(batch_size):
                base = (bidx * num_features + feat) * seq_length
                for s0 in range(0, seq_length, BLOCK):
                    offs = s0 + tl.arange(0, BLOCK)
                    mask = offs < seq_length
                    vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
                    s_sum += tl.sum(vals)
                    s_sq += tl.sum(vals * vals)
            mean = s_sum / total
            var = s_sq / total - mean * mean
            # Update running stats
            rm = tl.load(running_mean_ptr + feat)
            rv = tl.load(running_var_ptr + feat)
            new_rm = (1.0 - momentum) * rm + momentum * mean
            new_rv = (1.0 - momentum) * rv + momentum * var
            tl.store(running_mean_ptr + feat, new_rm)
            tl.store(running_var_ptr + feat, new_rv)
        else:
            mean = tl.load(running_mean_ptr + feat)
            var = tl.load(running_var_ptr + feat)
        inv_std = 1.0 / tl.sqrt(var + eps)
        # Apply normalization and hardtanh
        for bidx in range(batch_size):
            base = (bidx * num_features + feat) * seq_length
            for s0 in range(0, seq_length, BLOCK):
                offs = s0 + tl.arange(0, BLOCK)
                mask = offs < seq_length
                vals = tl.load(x_ptr + base + offs, mask=mask)
                result = (vals - mean) * inv_std * w + bval
                result = tl.minimum(tl.maximum(result, -1.0), 1.0)
                tl.store(out_ptr + base + offs, result, mask=mask)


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
        momentum = self.batchnorm.momentum
        is_training = self.training
        BLOCK = 1024
        grid = (256,)
        _bn1d_hardtanh_kernel[grid](
            x, self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            out, num_features, seq_length, batch_size, eps, momentum, is_training, BLOCK=BLOCK
        )
        return out
