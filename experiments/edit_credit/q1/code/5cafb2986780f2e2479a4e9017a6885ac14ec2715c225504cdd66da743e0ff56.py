import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_1d_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                             seq_length, eps,
                             BLK: tl.constexpr):
    # Each program handles one feature (channel) row of length seq_length.
    row = tl.program_id(0)
    base = row * seq_length
    offs = tl.arange(0, BLK)
    mask = offs < seq_length
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / seq_length
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / seq_length
    inv = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * inv
    if tl.max(tl.load(weight_ptr + row)) != 0 or True:
        w = tl.load(weight_ptr + row)
        b = tl.load(bias_ptr + row)
        y = y * w + b
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        x = x.contiguous()
        num_features, seq_length = x.shape
        out = torch.empty_like(x)
        if self.affine:
            weight = self.weight
            bias = self.bias
        else:
            weight = torch.ones(num_features, device=x.device)
            bias = torch.zeros(num_features, device=x.device)
        BLK = 128
        grid = (num_features,)
        _instance_norm_1d_kernel[grid](
            x, out, weight, bias, seq_length, self.eps, BLK=BLK,
        )
        return out
