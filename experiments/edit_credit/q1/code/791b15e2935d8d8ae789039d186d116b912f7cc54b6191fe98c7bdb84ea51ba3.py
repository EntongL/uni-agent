import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instnorm1d_kernel(x_ptr, out_ptr, seq_length, eps, num_features, affine,
                       BLOCK_N: tl.constexpr):
    # InstanceNorm1d: normalize each feature row over its full sequence length.
    # One program per feature row; x is [num_features, seq_length].
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < seq_length
    x = tl.load(x_ptr + row * seq_length + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / seq_length
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / seq_length
    y = diff * tl.math.rsqrt(var + eps)
    if affine:
        w = tl.load(x_ptr + num_features + row)
        b = tl.load(x_ptr + 2 * num_features + row)
        y = y * w + b
    tl.store(out_ptr + row * seq_length + cols, y, mask=mask, other=0.0)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.instance_norm = nn.InstanceNorm1d(
            num_features, eps=eps, momentum=momentum, affine=affine)

    def forward(self, num_features, eps, momentum, affine):
        seq_length = 128
        x = torch.randn(num_features, seq_length)
        out = torch.empty_like(x)
        grid = (num_features,)
        _instnorm1d_kernel[grid](x, out, seq_length, eps, num_features, affine,
                                 BLOCK_N=triton.next_power_of_2(seq_length))
        return out
