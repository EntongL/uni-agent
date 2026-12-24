import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    x_ptr, other_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    batch_size, channels, hw,
    eps, momentum,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * hw
    stride_n = channels * hw
    # Pass 1: compute mean
    total = 0.0
    for n in range(0, batch_size):
        row_base = n * stride_n + base
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
            total += tl.sum(vals)
    count = batch_size * hw
    mean = total / count
    # Pass 2: compute variance as sum((x - mean)^2) / N
    total_diff_sq = 0.0
    for n in range(0, batch_size):
        row_base = n * stride_n + base
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
            diff = vals - mean
            total_diff_sq += tl.sum(diff * diff)
    var = total_diff_sq / count
    # update running stats
    old_rm = tl.load(running_mean_ptr + c)
    old_rv = tl.load(running_var_ptr + c)
    new_rm = (1.0 - momentum) * old_rm + momentum * mean
    new_rv = (1.0 - momentum) * old_rv + momentum * var
    tl.store(running_mean_ptr + c, new_rm)
    tl.store(running_var_ptr + c, new_rv)
    # normalization params (train mode: use batch stats)
    inv_std = 1.0 / tl.sqrt(var + eps)
    gamma = tl.load(weight_ptr + c)
    beta = tl.load(bias_ptr + c)
    scale = gamma * inv_std
    shift = beta - mean * scale
    # write normalized + xor channel
    for n in range(0, batch_size):
        row_base = n * stride_n + base
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
            normed = vals * scale + shift
            normed_int = normed.to(tl.int32)
            other_int = tl.load(other_ptr + row_base + offs, mask=mask, other=0).to(tl.int32)
            xored = normed_int ^ other_int
            result = xored.to(tl.float32)
            tl.store(out_ptr + row_base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)
        eps = self.batch_norm.eps
        momentum = self.batch_norm.momentum
        grid = (channels,)
        _bn_xor_kernel[grid](
            x, self.other, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            out,
            batch_size, channels, hw,
            eps, momentum,
            BLOCK=256,
        )
        return out
