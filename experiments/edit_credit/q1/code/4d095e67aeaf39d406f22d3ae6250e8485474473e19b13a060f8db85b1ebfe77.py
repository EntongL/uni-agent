import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn2d_kernel(X, W, B, OUT,
                 M, HW,
                 eps,
                 NUM_PROGS,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    g0 = pid * (M // NUM_PROGS)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    for k in tl.range(0, M // NUM_PROGS):
        g = g0 + k
        base = X + g * HW + offs
        x = tl.load(base, mask=mask, other=0.0).to(tl.float32)

        s = tl.sum(x, axis=0)
        sq = tl.sum(x * x, axis=0)
        mean = s / HW
        var = sq / HW - mean * mean
        var = tl.maximum(var, 0.0)
        rstd = 1.0 / tl.sqrt(var + eps)

        w = tl.load(W + g)
        b = tl.load(B + g)
        y = (x - mean) * rstd * w + b

        obase = OUT + g * HW + offs
        tl.store(obase, y.to(OUT.dtype.element_ty), mask=mask)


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
        M = N * C
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        NUM_PROGS = 256
        _gn2d_kernel[(NUM_PROGS,)](x, self.weight, self.bias, out,
                                   M, HW, self.eps,
                                   NUM_PROGS,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
