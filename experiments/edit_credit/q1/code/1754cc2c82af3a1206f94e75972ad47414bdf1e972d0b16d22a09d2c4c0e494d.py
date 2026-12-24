import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_perbw_kernel(X, SM, SV, HW, NCHW, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    acc1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in tl.range(0, HW, BLOCK_SIZE):
        offs = k + tl.arange(0, BLOCK_SIZE)
        m = offs < HW
        xv = tl.load(X + i * HW + offs, mask=m, other=0.0).to(tl.float32)
        acc1 += xv
        acc2 += xv * xv
    s = tl.sum(acc1)
    s2 = tl.sum(acc2)
    cHW = tl.cast(HW, tl.float32)
    m = s / cHW
    v = s2 / cHW - m * m
    tl.store(SM + i, m)
    tl.store(SV + i, v)


@triton.jit
def _bn_apply_kernel(X, Y, SM, SV, Wt, Bt, RM, RV, eps, alpha, momentum,
                     N, C, HW, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    c = r % C
    b = r // C
    base = b * (C * HW) + c * HW
    s = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    cntHW = tl.cast(HW, tl.float32)
    for j in tl.range(0, HW, BLOCK_SIZE):
        offs = j + tl.arange(0, BLOCK_SIZE)
        m = offs < HW
        mv = tl.load(SM + base + offs, mask=m, other=0.0)
        vv = tl.load(SV + base + offs, mask=m, other=0.0)
        s += mv
        s2 += vv + mv * mv
    mean = s / (N * cntHW)
    var = s2 / (N * cntHW) - mean * mean
    rstd = tl.rsqrt(var + eps)
    w = tl.load(Wt + c)
    bv = tl.load(Bt + c)
    A = w * rstd
    B = w * bv - mean * A
    tl.store(RM + c, (1.0 - momentum) * tl.load(RM + c) + momentum * mean)
    tl.store(RV + c, (1.0 - momentum) * tl.load(RV + c) + momentum * (var + bv * bv))
    for w0 in tl.range(0, HW, BLOCK_SIZE):
        offs = w0 + tl.arange(0, BLOCK_SIZE)
        m = offs < HW
        xv = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
        yv = A * xv + B
        yv = tl.where(yv >= 0.0, yv, yv * alpha)
        tl.store(Y + base + offs, yv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self._eps = eps
        self._momentum = momentum
        self._alpha = alpha

    def forward(self, x):
        bn = self.batchnorm
        eps = self._eps
        momentum = self._momentum
        alpha = self._alpha
        training = bn.training and x.is_cuda

        N, C, H, W = x.shape
        HW = H * W
        NCHW = N * C * H * W
        out = torch.empty_like(x)

        if not training:
            mean = bn.running_mean
            var = bn.running_var
            rstd = torch.rsqrt(var + eps)
            g = (bn.weight * rstd).view(1, -1, 1, 1)
            b = (bn.bias - mean * (bn.weight * rstd)).view(1, -1, 1, 1)
            y = (x.float() * g + b).to(x.dtype)
            return torch.nn.functional.leaky_relu(y, alpha)

        dev = x.device
        SM = torch.empty(N * C, device=dev, dtype=torch.float32)
        SV = torch.empty(N * C, device=dev, dtype=torch.float32)
        RM = torch.zeros(C, device=dev, dtype=torch.float32)
        RV = torch.zeros(C, device=dev, dtype=torch.float32)
        _bn_perbw_kernel[(N * C,)](x, SM, SV, HW, NCHW, BLOCK_SIZE=HW)
        _bn_apply_kernel[(N * C,)](x, out, SM, SV, bn.weight, bn.bias, RM, RV,
                                   eps, alpha, momentum, N, C, HW, BLOCK_SIZE=1024)
        return out
