import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(x_ptr, weight_ptr, bias_ptr, running_mean_ptr,
                    running_var_ptr, other_ptr, out_ptr,
                    batch_size, num_features, height, width,
                    BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) slice.
    # Grid: (batch_size * num_features,)
    pid = tl.program_id(0)
    b = pid // num_features
    c = pid % num_features

    # Total elements in this (b, c) slice
    total = height * width

    # Compute mean and variance over the slice
    _sum = tl.zeros((), dtype=tl.float32)
    _sq_sum = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(x_ptr + (b * num_features + c) * total + idx, mask=mask, other=0.0)
        _sum += tl.sum(vals)
        _sq_sum += tl.sum(vals * vals)

    mean = _sum / total
    var = _sq_sum / total - mean * mean
    # Use unbiased variance (like PyTorch BatchNorm2d in train mode)
    var_unbiased = var * total / (total - 1)

    # eps for numerical stability
    eps = 1e-5
    inv_std = 1.0 / tl.sqrt(var_unbiased + eps)

    # Load weight and bias for this channel
    w = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)

    # Normalize and apply xor
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x_idx = (b * num_features + c) * total + idx
        vals = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
        normed = (vals - mean) * inv_std * w + bias
        normed_int = normed.to(tl.int32)
        other_val = tl.load(other_ptr + x_idx, mask=mask, other=0)
        result = (normed_int ^ other_val).to(tl.float32)
        tl.store(out_ptr + x_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        x = x.contiguous()
        other = self.other.contiguous()
        batch_size, num_features, height, width = x.shape
        total_elements = batch_size * num_features * height * width

        out = torch.empty_like(x)

        BLOCK = 1024
        grid = (batch_size * num_features,)

        _bn_xor_kernel[grid](
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            other, out,
            batch_size, num_features, height, width,
            BLOCK=BLOCK,
        )
        return out
