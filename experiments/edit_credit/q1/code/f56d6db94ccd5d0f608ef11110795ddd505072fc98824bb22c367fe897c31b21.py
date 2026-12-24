import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats(X, Mean, Var, N, C, H, W, eps,
              BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    HW = H * W
    s0 = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32)
    s1 = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32)
    for hi in tl.range(0, H, BLOCK_H):
        hi_off = (hi + tl.arange(0, BLOCK_H)) * W
        for wi in tl.range(0, W, BLOCK_W):
            wi_off = wi + tl.arange(0, BLOCK_W)
            idx = n * (C * HW) + c * HW + hi_off[:, None] + wi_off[None, :]
            x = tl.load(X + idx)
            s0 += x
            s1 += x * x
    mean = tl.sum(s0) / HW
    var = tl.sum(s1) / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(Mean + n * C + c, mean)
    tl.store(Var + n * C + c, rstd)


@triton.jit
def _gn_apply(X, Y, Mean, Var, Weight, Bias, N, C, H, W, eps,
              AFFINE: tl.constexpr,
              BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    HW = H * W
    mean = tl.load(Mean + n * C + c)
    rstd = tl.load(Var + n * C + c)
    if AFFINE:
        wt = tl.load(Weight + c)
        b = tl.load(Bias + c)
    else:
        wt = 1.0
        b = 0.0
    for hi in tl.range(0, H, BLOCK_H):
        hi_off = (hi + tl.arange(0, BLOCK_H)) * W
        for wi in tl.range(0, W, BLOCK_W):
            wi_off = wi + tl.arange(0, BLOCK_W)
            idx = n * (C * HW) + c * HW + hi_off[:, None] + wi_off[None, :]
            x = tl.load(X + idx)
            y = (x - mean) * rstd * wt + b
            tl.store(Y + idx, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        Mean = torch.empty((N, C), device=x.device, dtype=torch.float32)
        Var = torch.empty((N, C), device=x.device, dtype=torch.float32)
        Y = torch.empty_like(x)
        grid = (N, C)
        _gn_stats[grid](x, Mean, Var, N, C, H, W, self.eps,
                        BLOCK_H=8, BLOCK_W=8)
        _gn_apply[grid](x, Y, Mean, Var, self.weight, self.bias,
                        N, C, H, W, self.eps, AFFINE=self.affine,
                        BLOCK_H=8, BLOCK_W=8)
        return Y
