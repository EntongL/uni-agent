import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meanvar_fp32(X, MEAN, VAR, C, HW, M,
                  BHW: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    row = b * M + c * HW
    base = row + tl.arange(0, BHW)
    x = tl.load(X + base)
    cnt = HW
    s1 = tl.sum(x, 0)
    mean = s1 / cnt
    xdev = x - mean
    var = tl.sum(xdev * xdev, 0) / cnt
    var = tl.where(var < 0.0, 0.0, var)
    tl.store(MEAN + c, mean)
    tl.store(VAR + c, var)


@triton.jit
def _meanvar_fp64(X, MEAN, VAR, C, HW, M,
                  BHW: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    row = b * M + c * HW
    base = row + tl.arange(0, BHW)
    x = tl.load(X + base)
    xf = x.to(tl.float64)
    cnt = tl.cast(HW, tl.float64)
    s1 = tl.sum(xf, 0)
    mean = s1 / cnt
    xdev = xf - mean
    var = tl.sum(xdev * xdev, 0) / cnt
    var = tl.where(var < 0.0, 0.0, var)
    tl.store(MEAN + c, mean.to(tl.float32))
    tl.store(VAR + c, var.to(tl.float32))


@triton.jit
def _apply_kernel(X, OUT, MEAN, VAR, WEIGHT, BIAS, HW, M, eps, alpha,
                  BHW: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    base = b * M + c * HW + tl.arange(0, BHW)
    x = tl.load(X + base)
    mu = tl.load(MEAN + c)
    va = tl.load(VAR + c)
    w = tl.load(WEIGHT + c)
    bb = tl.load(BIAS + c)
    std = tl.sqrt(va + eps)
    y = ((x - mu) / std) * w + bb
    y = tl.where(y > 0.0, y, alpha * y)
    tl.store(OUT + base, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps, momentum)
        self.lr = nn.LeakyReLU(negative_slope=alpha)
        self.alpha = alpha

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        M = C * HW
        x2 = x.view(N, M)
        eps = float(self.bn.eps)
        alpha = float(self.lr.negative_slope)
        weight = self.bn.weight.detach().float()
        bias = self.bn.bias.detach().float()
        rm = self.bn.running_mean
        rv = self.bn.running_var

        mean_b = torch.empty(C, dtype=torch.float32, device=x.device)
        var_b = torch.empty(C, dtype=torch.float32, device=x.device)
        _meanvar_fp64[(C, N)](x2, mean_b, var_b, C, HW, M, BHW=HW)

        out = torch.empty_like(x2)
        _apply_kernel[(C, N)](x2, out, mean_b, var_b, weight, bias,
                              HW, M, eps, alpha, BHW=HW)
        rm.copy_((1.0 - self.bn.momentum) * rm + self.bn.momentum * mean_b)
        rv.copy_((1.0 - self.bn.momentum) * rv + self.bn.momentum * var_b)
        return out.view(N, C, H, W)
