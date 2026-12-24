import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, running_mean_ptr, running_var_ptr, weight_ptr, bias_ptr, other_ptr,
    out_ptr, num_channels, numel,
    eps, running,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel across the full N*H*W extent.
    ch = tl.program_id(0)
    base = ch * (numel // num_channels)
    n_per_ch = numel // num_channels

    # load channel data and compute stats
    total = n_per_ch
    acc_sum = tl.zeros((1,), dtype=tl.float32)
    acc_sq = tl.zeros((1,), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        acc_sum += tl.sum(v)
        acc_sq += tl.sum(v * v)

    count = total.to(tl.float32)
    mean = acc_sum / count
    # Training mode uses unbiased variance (N-1), eval uses running_var
    var_biased = acc_sq / count - mean * mean
    # Unbiased: var_unbiased = var_biased * N / (N-1)
    var_unbiased = var_biased * count / (count - 1.0)
    var_unbiased = tl.maximum(var_unbiased, 0.0)

    # Load running stats
    mean_r = tl.load(running_mean_ptr + ch).to(tl.float32)
    var_r = tl.load(running_var_ptr + ch).to(tl.float32)
    mean_r = tl.full((1,), mean_r, dtype=tl.float32)
    var_r = tl.full((1,), var_r, dtype=tl.float32)

    # Select based on mode
    mean_sel = tl.where(running, mean_r, mean)
    var_sel = tl.where(running, var_r, var_unbiased)
    scale_sel = 1.0 / tl.sqrt(var_sel + eps)

    w = tl.load(weight_ptr + ch)
    b = tl.load(bias_ptr + ch)

    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        norm = (v - mean_sel) * scale_sel
        norm = norm * w + b
        xint = norm.to(tl.int32)
        o = tl.load(other_ptr + base + idx, mask=mask, other=0).to(tl.int32)
        res = xint ^ o
        tl.store(out_ptr + base + idx, res.to(tl.float32), mask=mask)


def _bn2d_forward(x, weight, bias, running_mean, running_var, other, eps, training):
    out = torch.empty_like(x)
    num_channels = x.shape[1]
    numel = x.numel()
    grid = (num_channels,)
    _bn2d_xor_kernel[grid](
        x, running_mean, running_var, weight, bias, other, out,
        num_channels, numel, eps, (not training),
        BLOCK=4096,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        eps = self.batch_norm.eps
        training = self.batch_norm.training
        return _bn2d_forward(
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.other, eps, training,
        )
