import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(x_ptr, weight_ptr, bias_ptr, other_ptr, out_ptr,
                    num_features, height, width,
                    BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) slice.
    # Grid: (batch_size * num_features,)
    pid = tl.program_id(0)
    b = pid // num_features
    c = pid % num_features

    total = height * width
    base = (b * num_features + c) * total

    # Pass 1: compute mean using float64 accumulation for precision
    _sum = tl.zeros((), dtype=tl.float64)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        _sum += tl.sum(vals.to(tl.float64))
    mean = _sum / total

    # Pass 2: compute variance using float64 accumulation
    _sq_sum = tl.zeros((), dtype=tl.float64)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        diff = vals.to(tl.float64) - mean
        _sq_sum += tl.sum(diff * diff)

    # Unbiased variance (Bessel's correction), same as PyTorch train mode
    var = _sq_sum / (total - 1)

    eps = tl.float64(1e-5)
    inv_std = (tl.float64(1.0) / tl.sqrt(var + eps)).to(tl.float32)
    mean_f32 = mean.to(tl.float32)

    # Load weight and bias for this channel
    w = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)

    # Pass 3: normalize and apply xor
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x_idx = base + idx
        vals = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
        normed = (vals - mean_f32) * inv_std * w + bias
        normed_int = normed.to(tl.int32)
        other_val = tl.load(other_ptr + x_idx, mask=mask, other=0.0).to(tl.int32)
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

        out = torch.empty_like(x)

        BLOCK = 1024
        grid = (batch_size * num_features,)

        _bn_xor_kernel[grid](
            x, self.batch_norm.weight, self.batch_norm.bias,
            other, out,
            num_features, height, width,
            BLOCK=BLOCK,
        )
        return out
