import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm1d_kernel(x_ptr, w_ptr, b_ptr, out_ptr, L, eps, BLOCK_SIZE: tl.constexpr):
    # One program per channel (row).  Row index = pid(0).
    row = tl.program_id(0)
    base = x_ptr + row * L
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < L

    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / L
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / L
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + row).to(tl.float32)
    b = tl.load(b_ptr + row).to(tl.float32)

    y = (xc * rstd) * w + b
    tl.store(out_ptr + row * L + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        # Match nn.InstanceNorm1d defaults: weight=ones, bias=zeros, no buffers used here.
        self.register_parameter("weight", nn.Parameter(torch.ones(num_features)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(num_features)))

    def forward(self, x):
        # x shape: (C, L) for InstanceNorm1d.
        C, L = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(L)
        _instance_norm1d_kernel[(C,)](x, self.weight, self.bias, out, L, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
