import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bnlr_fused_kernel(X, W, B, OUT, alpha, eps, HW,
                       x_s0, x_s1, x_s2, x_s3,
                       o_s0, o_s1, o_s2, o_s3,
                       Cc, Mc, HWBLK, CBLK):
    pid = tl.program_id(0)
    c = tl.arange(0, CBLK)
    hw = tl.arange(0, HWBLK)
    cmask = c < Cc
    hwmask = hw < HW

    xb = X + pid * x_s0
    ob = OUT + pid * o_s0
    c2 = c[:, None]
    hw1 = hw[None, :]
    xrow = c2 * x_s1 + hw1 * x_s2
    orow = c2 * o_s1 + hw1 * o_s2
    cm2 = cmask[:, None]
    loadmask = cm2 & (hw1 < HW)

    s1 = tl.zeros((CBLK, HWBLK), tl.float32)
    s2 = tl.zeros((CBLK, HWBLK), tl.float32)
    for k in range(0, HW, HWBLK):
        v = tl.load(xb + xrow + k * x_s3, mask=loadmask, other=0.0).to(tl.float32)
        s1 += v
        s2 += v * v
    sumv = tl.sum(s1, axis=1)
    sumq = tl.sum(s2, axis=1)
    mean = sumv / Mc
    var = sumq / Mc - mean * mean
    var = tl.maximum(var, 0.0)
    inv = tl.rsqrt(var + eps)
    w = tl.load(W + c, mask=cmask, other=0.0).to(tl.float32)
    b = tl.load(B + c, mask=cmask, other=0.0).to(tl.float32)
    a = w * inv
    bb = b - mean * a

    for k in range(0, HW, HWBLK):
        v = tl.load(xb + xrow + k * x_s3, mask=loadmask, other=0.0).to(tl.float32)
        y = (v - mean[:, None]) * a[:, None] + bb[:, None]
        y = tl.where(y < 0.0, y * alpha, y)
        tl.store(ob + orow + k * o_s3, y, mask=loadmask)


def _p2(n):
    n = int(n)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _hw_block(hw):
    b = 128
    while b > hw:
        b //= 2
    return b


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.alpha = float(alpha)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features), persistent=True)
        self.register_buffer('running_var', torch.ones(num_features), persistent=True)
        self.register_buffer('_bn_num_batches_tracked', torch.tensor(0, dtype=torch.long), persistent=True)

    def forward(self, x):
        N, C, H, W_ = x.shape
        Nc = int(N)
        Cc = int(C)
        Hc = int(H)
        Wc = int(W_)
        HW = Hc * Wc
        Mc = float(Nc * HW)
        eps = float(self.eps)
        alpha = float(self.alpha)

        out = torch.empty((Nc, Cc, Hc, Wc), dtype=x.dtype, device=x.device)

        x_s0 = int(x.stride(0))
        x_s1 = int(x.stride(1))
        x_s2 = int(x.stride(2))
        x_s3 = int(x.stride(3))
        o_s0 = Cc * Hc * Wc
        o_s1 = Hc * Wc
        o_s2 = Wc
        o_s3 = 1

        HWBLK = _hw_block(HW)
        CBLK = _p2(Cc)

        _bnlr_fused_kernel[(Nc,)](
            x, self.weight, self.bias, out, alpha, eps, HW,
            x_s0, x_s1, x_s2, x_s3,
            o_s0, o_s1, o_s2, o_s3,
            Cc, Mc, HWBLK, CBLK,
        )
        return out
