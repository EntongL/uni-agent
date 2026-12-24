import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(x_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr,
                    other_ptr, out_ptr, num_features, height, width,
                    BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) slice.
    # Grid: (batch_size * num_features,)
    pid = tl.program_id(0)
    b = pid // num_features
    c = pid % num_features

    total = height * width
    base = (b * num_features + c) * total

    # Load pre-computed mean and var for this (batch, channel)
    mean = tl.load(mean_ptr + b * num_features + c)
    var = tl.load(var_ptr + b * num_features + c)

    eps = 1e-5
    inv_std = 1.0 / tl.sqrt(var + eps)

    # Load weight and bias for this channel
    w = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)

    # Load all elements, normalize, and XOR
    idx = tl.arange(0, BLOCK)
    mask = idx < total
    vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
    normed = (vals - mean) * inv_std * w + bias
    normed_int = normed.to(tl.int32)
    other_val = tl.load(other_ptr + base + idx, mask=mask, other=0.0).to(tl.int32)
    result = (normed_int ^ other_val).to(tl.float32)
    tl.store(out_ptr + base + idx, result, mask=mask)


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

        # Compute batch statistics using PyTorch for exact numerical match
        # Shape: (batch_size * num_features,)
        x_2d = x.view(batch_size * num_features, height * width)
        mean = x_2d.mean(dim=1)  # (batch_size * num_features,)
        var = x_2d.var(dim=1, unbiased=True)  # (batch_size * num_features,)

        out = torch.empty_like(x)

        BLOCK = 1024
        grid = (batch_size * num_features,)

        _bn_xor_kernel[grid](
            x, mean, var,
            self.batch_norm.weight, self.batch_norm.bias,
            other, out,
            num_features, height, width,
            BLOCK=BLOCK,
        )
        return out
