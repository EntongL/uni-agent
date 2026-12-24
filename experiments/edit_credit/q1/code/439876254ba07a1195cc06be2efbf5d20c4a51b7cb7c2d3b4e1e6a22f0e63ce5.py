import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lr_bn_train_kernel(Xp, Wp, Bp, Outp,
                        N, C, eps, neg_slope,
                        BN: tl.constexpr):
    c0 = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    mask_n = offs_n < N
    xp = Xp + offs_n * C + c0
    x = tl.load(xp, mask=mask_n, other=0.0)
    xr = tl.where(x > 0.0, x, neg_slope * x)
    xn = tl.where(mask_n, xr, 0.0)
    s = tl.sum(xn, 0)
    mean = s / N
    d = xn - mean
    var = tl.sum(d * d, 0) / (N - 1)
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(Wp + c0)
    b = tl.load(Bp + c0)
    y = (xr - mean) * rstd * w + b
    op = Outp + offs_n * C + c0
    tl.store(op, y, mask=mask_n)


@triton.jit
def _lr_bn_eval_kernel(Xp, Wp, Bp, RMp, RVp, Outp,
                       N, C, eps, neg_slope,
                       BN: tl.constexpr):
    c0 = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    mask_n = offs_n < N
    xp = Xp + offs_n * C + c0
    x = tl.load(xp, mask=mask_n, other=0.0)
    xr = tl.where(x > 0.0, x, neg_slope * x)
    rm = tl.load(RMp + c0)
    rv = tl.load(RVp + c0)
    rstd = 1.0 / tl.sqrt(rv + eps)
    w = tl.load(Wp + c0)
    b = tl.load(Bp + c0)
    y = (xr - rm) * rstd * w + b
    op = Outp + offs_n * C + c0
    tl.store(op, y, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super(ModelNew, self).__init__()
        self.leavey_relu = nn.LeakyReLU(negative_slope=scaling_factor, inplace=False)
        self.batchnorm1d = nn.BatchNorm1d(in_features, affine=affine)
        self._neg_slope = scaling_factor

    def forward(self, x):
        bn = self.batchnorm1d
        x2 = x.contiguous()
        shape = x2.shape
        if x2.dim() == 2:
            N, C = shape
        else:
            C = shape[-1]
            N = x2.numel() // C
            x2 = x2.reshape(-1, C)
        out = torch.empty_like(x2)
        eps = bn.eps
        BN = max(16, triton.next_power_of_2(N))
        grid = (C,)
        if bn.training:
            _lr_bn_train_kernel[grid](
                x2, bn.weight, bn.bias, out,
                N, C, eps, self._neg_slope, BN=BN)
        else:
            _lr_bn_eval_kernel[grid](
                x2, bn.weight, bn.bias, bn.running_mean, bn.running_var, out,
                N, C, eps, self._neg_slope, BN=BN)
        return out.reshape(shape)
