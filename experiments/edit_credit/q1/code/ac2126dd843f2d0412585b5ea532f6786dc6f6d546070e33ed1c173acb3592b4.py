import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn2d_kernel(X, W, B, OUT,
                 HW,
                 eps,
                 G: tl.constexpr,
                 HW_B: tl.constexpr):
    pid = tl.program_id(0)
    g0 = pid * G
    goffs = g0 + tl.arange(0, G)
    offs2 = goffs[:, None] * HW + tl.arange(0, HW_B)[None, :]
    mask = (tl.arange(0, HW_B)[None, :] < HW)
    x = tl.load(X + offs2, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=1) / HW
    sq = tl.sum(x * x, axis=1) / HW
    var = tl.maximum(sq - mean * mean, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + goffs)
    b = tl.load(B + goffs)
    y = (x - mean[:, None]) * rstd[:, None] * w[:, None] + b[:, None]

    tl.store(OUT + offs2, y.to(OUT.dtype.element_ty), mask=mask)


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
        HW_B = triton.next_power_of_2(HW)
        G = 16
        grid = M // G
        _gn2d_kernel[(grid,)](x, self.weight, self.bias, out,
                              HW, self.eps,
                              G=G, HW_B=HW_B)
        return out
