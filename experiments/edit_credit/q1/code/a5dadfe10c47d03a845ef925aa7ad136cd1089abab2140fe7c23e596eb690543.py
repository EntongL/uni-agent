import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instnorm1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    L, eps,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per channel (feature). x is (C, L), weight/bias are (C,).
    c = tl.program_id(0)
    base = x_ptr + c * L

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < L

    x = tl.load(base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / L
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / L
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    y = (xc * rstd) * w + b
    y = tl.where(mask, y, 0.0)
    tl.store(out_ptr + c * L + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        if x.dim() == 2:
            C, L = x.shape
        else:
            C, L = x.shape[1], x.shape[2]
        x = x.reshape(C, L)
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(L)
        if self.affine:
            weight = self.weight
            bias = self.bias
        else:
            weight = x.new_ones(1)
            bias = x.new_zeros(1)

        _instnorm1d_kernel[(C,)](
            x, weight, bias, out,
            L, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x.shape)
