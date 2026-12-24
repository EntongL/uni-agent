import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn2d_kernel(X, W, B, OUT,
                 M, HW, C,
                 eps,
                 BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    cbase = pid_c * HW
    nbase = pid_n * C * HW

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    base = X + nbase + cbase + offs
    x = tl.load(base, mask=mask, other=0.0).to(tl.float32)

    s = tl.sum(x, axis=0)
    sq = tl.sum(x * x, axis=0)
    mean = s / HW
    var = sq / HW - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    y = (x - mean) * rstd

    w = tl.load(W + pid_c)
    b = tl.load(B + pid_c)
    y = y * w + b

    tl.store(OUT + nbase + cbase + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _gn2d_kernel[(N, C)](x, self.weight, self.bias, out,
                             N, HW, C, self.eps,
                             BLOCK_SIZE=BLOCK_SIZE)
        return out
