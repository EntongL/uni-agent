import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_hw_kernel(X, S1, S2, N, C, HW, NCHW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    hw = pid % HW
    ch = pid // HW
    c = ch % C
    n = ch // C
    base = X + (n * C + c) * HW + hw
    acc1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in tl.range(0, N):
        xv = tl.load(base + k * NCHW).to(tl.float32)
        acc1 += xv
        acc2 += xv * xv
    tl.store(S1 + pid, tl.sum(acc1))
    tl.store(S2 + pid, tl.sum(acc2))


@triton.jit
def _bn_mean_kernel(S1, S2, M1, V1, HW, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    nHW = HW
    acc1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for j in tl.range(0, nHW):
        i = c * nHW + j
        a1 = tl.load(S1 + i)
        a2 = tl.load(S2 + i)
        acc1 += a1
        acc2 += a2
    cnt = tl.cast(HW, tl.float32)
    s = tl.sum(acc1)
    s2 = tl.sum(acc2)
    m = s / cnt
    v = s2 / cnt - m * m
    tl.store(M1 + c, m)
    tl.store(V1 + c, v)


@triton.jit
def _bn_apply_kernel(X, Y, M1, V1, RM, RV, Wt, Bt, eps, alpha,
                     momentum, C, HW, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    c = i % C
    b = i // C
    HWf = tl.cast(HW, tl.float32)
    m1 = tl.load(M1 + c)
    v1 = tl.load(V1 + c)
    r1 = tl.rsqrt(v1 + eps)
    a1 = -m1 * r1
    d1 = a1 * a1
    a2 = -m1 * r1
    d2 = r1 * r1
    e = tl.rsqrt(d1 + eps)
    A = e * (a1 + a2)
    Bc = e * (a1 * a2)
    g = tl.load(Wt + c)
    bb = tl.load(Bt + c)
    A = g * A
    B = g * bb + Bc
    y = tl.load(X + i).to(tl.float32)
    yv = A * y + B
    yv = tl.where(yv >= 0.0, yv, yv * alpha)
    tl.store(Y + i, yv)
    rmean = tl.load(RM + c)
    rvar = tl.load(RV + c)
    nmean = A
    eL1sq = d1 + d2 + d2
    tl.store(RM + c, (1.0 - momentum) * rmean + momentum * nmean)
    tl.store(RV + c, (1.0 - momentum) * rvar + momentum * (eL1sq + bb * bb))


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
        S1 = torch.empty(C * HW, device=dev, dtype=torch.float32)
        S2 = torch.empty(C * HW, device=dev, dtype=torch.float32)
        M1 = torch.empty(C, device=dev, dtype=torch.float32)
        V1 = torch.empty(C, device=dev, dtype=torch.float32)
        RM = torch.zeros(C, device=dev, dtype=torch.float32)
        RV = torch.zeros(C, device=dev, dtype=torch.float32)
        _bn_hw_kernel[(C * HW,)](x, S1, S2, N, C, HW, NCHW, BLOCK_SIZE=N)
        _bn_mean_kernel[(C,)](S1, S2, M1, V1, HW, BLOCK_SIZE=1024)
        _bn_apply_kernel[(N * C,)](x, out, M1, V1, RM, RV,
                                   bn.weight, bn.bias, eps, alpha, momentum,
                                   C, HW, BLOCK_SIZE=1)
        return out
