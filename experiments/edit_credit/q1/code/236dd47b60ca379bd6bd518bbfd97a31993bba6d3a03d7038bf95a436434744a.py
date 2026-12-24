import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instnorm1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                       L, eps,
                       BLOCK_SIZE: tl.constexpr):
    # one program per channel (row)
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < L

    base = x_ptr + c * L
    x = tl.load(base + offs, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / L
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / L
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd

    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    y = y * w + b

    tl.store(out_ptr + c * L + offs, y, mask=mask)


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
        C, L = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(L)
        _instnorm1d_kernel[(C,)](x, self.weight, self.bias, out,
                                 L, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
