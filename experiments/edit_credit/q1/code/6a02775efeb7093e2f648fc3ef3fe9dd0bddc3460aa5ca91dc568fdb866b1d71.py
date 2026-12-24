import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instnorm1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr, seq_length, eps,
                        BLOCK: tl.constexpr):
    # one program per channel (row); x is [num_features, seq_length]
    row = tl.program_id(0)
    base = x_ptr + row * seq_length
    cols = tl.arange(0, BLOCK)
    mask = cols < seq_length
    x = tl.load(base + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / seq_length
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / seq_length
    inv = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * inv
    w = tl.load(weight_ptr + row)
    b = tl.load(bias_ptr + row)
    y = y * w + b
    tl.store(out_ptr + row * seq_length + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        out = torch.empty_like(x)
        seq_length = x.shape[-1]
        BLOCK = max(16, triton.next_power_of_2(seq_length))
        grid = (self.num_features,)
        _instnorm1d_kernel[grid](
            x, self.weight, self.bias, out, seq_length, self.eps,
            BLOCK=BLOCK,
        )
        return out
