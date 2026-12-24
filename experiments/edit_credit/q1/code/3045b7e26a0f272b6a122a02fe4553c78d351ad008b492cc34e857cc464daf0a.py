import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meanvar(X, Mean, Var,
             B, C, HW,
             BLOCK: tl.constexpr):
    # flat 1D grid of B*C programs; per (b,c) fp32 mean/var over the HW slice.
    # (mean/var of the per-(b,c) permuted rolled values equals mean/var of the
    #  raw slice, since a permuted multiset has identical sum and sumsq.)
    bc = tl.program_id(0)
    b = bc // C
    c = bc - b * C
    base = X + ((b * C + c) * HW)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    sq = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    for j in tl.range(0, HW, BLOCK):
        m = (j + offs) < HW
        x = tl.load(base + (j + offs), mask=m, other=0.0).to(tl.float32)
        total += x
        sq += x * x
    mean = tl.sum(total) / HW
    var = tl.sum(sq) / HW - mean * mean
    tl.store(Mean + bc, mean)
    tl.store(Var + bc, var)


@triton.jit
def _roll_apply(X, Y, Mean, Var, Wt, Bs,
                B, C, H, W, D,
                shiftB, shiftH, shiftW, eps,
                N,
                BLOCK: tl.constexpr):
    # elementwise affine over the rolled values gathered from X.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    for i in tl.range(pid * BLOCK, N, BLOCK * tl.num_programs(0)):
        t = i + offs
        d = t % D
        w = (t // D) % W
        h = (t // (D * W)) % H
        c = (t // (D * W * H)) % C
        b = t // (D * W * H * C)
        sb = (b - shiftB) % B
        sc = (c - shiftH) % C
        sh = (h - shiftW) % H
        mean = tl.load(Mean + sb * C + sc)
        var = tl.load(Var + sb * C + sc)
        wt = tl.load(Wt + c)
        bs = tl.load(Bs + c)
        scale = wt / tl.sqrt(var + eps)
        shift = bs - mean * scale
        src = ((sb * C + sc) * H + sh) * W * D + w * D + d
        x = tl.load(X + src)
        y = x * scale + shift
        tl.store(Y + t, y.to(Y.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        dev = x.device
        shift = self.roll_amount
        sb = shift % B
        sh = shift % H
        sw = shift % W

        eps = self.batchnorm.eps
        N = B * C * H * W * D
        HW = H * W * D

        mean = torch.empty(B * C, device=dev, dtype=torch.float32)
        var = torch.empty(B * C, device=dev, dtype=torch.float32)
        y = torch.empty_like(x)

        # Pass A: per-(b,c) fp32 mean/var of the raw slice (== rolled stats).
        # flat 1D grid of B*C = 8192 programs (each <= 65535).
        _meanvar[(B * C,)](x, mean, var, B, C, HW, BLOCK=128)

        # Pass B: elementwise affine over rolled values using real weight/bias.
        # fixed 1D grid of 256 programs; each loops N elements.
        _roll_apply[(256,)](x, y, mean, var,
                            self.batchnorm.weight, self.batchnorm.bias,
                            B, C, H, W, D, sb, sh, sw, eps,
                            N, BLOCK=128)

        return y
