import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_hw_kernel(X, S1, S2, N, NCHW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid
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
    acc1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for j in tl.range(0, HW):
        i = c * HW + j
        acc1 += tl.load(S1 + i)
        acc2 += tl.load(S2 + i)
    cnt = tl.cast(HW, tl.float32)
    s1 = tl.sum(acc1)
    s2 = tl.sum(acc2)
    m = s1 / cnt
    v = s2 / cnt - m * m
    tl.store(M1 + c, m)
    tl.store(V1 + c, v)


@triton.jit
def _bn_apply_kernel(X, Y, M1, V1, RM, RV, Wt, Bt,
                     eps, alpha, momentum, C, HW, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    c = i % C
    m1 = tl.load(M1 + c)
    v1 = tl.load(V1 + c)
    g = tl.load(Wt + c)
    bb = tl.load(Bt + c)
    invstd = tl.rsqrt(v1 + eps)
    x = tl.load(X + i).to(tl.float32)
    y = g * (x - m1) * invstd + bb
    y = tl.where(y >= 0.0, y, alpha * y)
    tl.store(Y + i, y)
    rmean = tl.load(RM + c)
    rvar = tl.load(RV + c)
    nmean = m1
    eL1sq = m1 * m1 + v1
    tl.store(RM + c, (1.0 - momentum) * rmean + momentum * nmean)
    tl.store(RV + c, (1.0 - momentum) * rvar + momentum * eL1sq)


@triton.jit
def _eval_lrelu_kernel(X, Y, G, B, alpha, C, HW, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    c = i % C
    g = tl.load(G + c)
    b = tl.load(B + c)
    x = tl.load(X + i).to(tl.float32)
    y = x * g + b
    y = tl.where(y >= 0.0, y, alpha * y)
    tl.store(Y + i, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self._eps = eps
        self._momentum = momentum

    def forward(self, x):
        bn = self.batchnorm
        eps = self._eps
        momentum = self._momentum
        alpha = float(self.leakyrelu.negative_slope)
        training = bn.training and x.is_cuda

        N, C, H, W = x.shape
        HW = H * W
        NCHW = N * C * H * W
        out = torch.empty_like(x)

        if not training:
            var = bn.running_var.float()
            mean = bn.running_mean.float()
            w = bn.weight.float()
            b = bn.bias.float()
            rstd = torch.rsqrt(var + eps)
            g = (w * rstd).view(-1).contiguous()
            bb = (b - mean * w * rstd).view(-1).contiguous()
            _eval_lrelu_kernel[(N * C,)](x, out, g, bb, alpha, C, HW, BLOCK_SIZE=1)
            return out

        dev = x.device
        S1 = torch.empty(C * HW, device=dev, dtype=torch.float32)
        S2 = torch.empty(C * HW, device=dev, dtype=torch.float32)
        M1 = torch.empty(C, device=dev, dtype=torch.float32)
        V1 = torch.empty(C, device=dev, dtype=torch.float32)
        RM = torch.zeros(C, device=dev, dtype=torch.float32)
        RV = torch.zeros(C, device=dev, dtype=torch.float32)
        _bn_hw_kernel[(C * HW,)](x, S1, S2, N, NCHW, BLOCK_SIZE=N)
        _bn_mean_kernel[(C,)](S1, S2, M1, V1, HW, BLOCK_SIZE=1024)
        _bn_apply_kernel[(N * C,)](x, out, M1, V1, RM, RV,
                                   bn.weight, bn.bias,
                                   eps, alpha, momentum, C, HW, BLOCK_SIZE=1)
        return out
