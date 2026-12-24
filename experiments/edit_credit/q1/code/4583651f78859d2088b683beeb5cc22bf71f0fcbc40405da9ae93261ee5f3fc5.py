import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    num_features, seq_length, batch_size, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    total_items = batch_size * num_features
    for item in range(pid, total_items, total_programs):
        bidx = item // num_features
        feat = item % num_features
        mean = tl.load(running_mean_ptr + feat)
        var = tl.load(running_var_ptr + feat)
        w = tl.load(weight_ptr + feat)
        bval = tl.load(bias_ptr + feat)
        inv_std = 1.0 / tl.sqrt(var + eps)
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
        BLOCK = 1024
        grid = (256,)
        _bn1d_hardtanh_kernel[grid](
            x, self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            out, num_features, seq_length, batch_size, eps, BLOCK=BLOCK
        )
        return out
