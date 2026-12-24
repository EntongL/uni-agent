import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instnorm1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                        num_features, seq_length, eps,
                        BLK: tl.constexpr):
    c = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < seq_length
    x = tl.load(x_ptr + c * seq_length + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / seq_length
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / seq_length
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    y = (x - mean) * inv * w + b
    tl.store(out_ptr + c * seq_length + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = torch.ones(num_features)
        self.bias = torch.zeros(num_features)

    def forward(self, x):
        out = torch.empty_like(x)
        c = self.num_features
        s = x.shape[1]
        BLK = triton.next_power_of_2(s)
        _instnorm1d_kernel[(c,)](
            x, self.weight, self.bias, out,
            c, s, self.eps,
            BLK=BLK,
        )
        return out
