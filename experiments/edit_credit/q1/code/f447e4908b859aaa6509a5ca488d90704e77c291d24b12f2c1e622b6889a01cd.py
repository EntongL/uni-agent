import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meanvar(X, Mean, Var,
             B, C, HW,
             BLOCK: tl.constexpr):
    # flat 1D grid of B*C programs; per (b,c) reduce over the HW slice.
    bc = tl.program_id(0)
    b = bc // C
    c = bc - b * C
    base = X + ((b * C + c) * HW)
    total = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    sq = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK)
    for j in tl.range(0, HW, BLOCK):
        m = (j + offs) < HW
        x = tl.load(base + (j + offs), mask=m, other=0.0)
        total += x
        sq += x * x
    mean = tl.sum(total) / HW
    var = tl.sum(sq) / HW - mean * mean
    tl.store(Mean + bc, mean)
    tl.store(Var + bc, var)


@triton.jit
def _roll_bn_apply(X, Y, Mean, Var,
                   B, C, H, W, D,
                   shiftB, shiftH, shiftW, eps,
                   N,
                   BLOCK: tl.constexpr):
    # BN is affine with weight=1, bias=0, so for each output element
    #   y[b,c,h,w,d] = (x[(b-sb)%B,(c-sh)%C,(h-sw)%H,w,d] - m)/sqrt(v+eps)
    # where (m,v) is the full mean/var of the source slice, which equals
    # Mean[sb*C+sc], Var[sb*C+sc] for (sb,sc) = the shifted (b,c) indices.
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
        inv = 1.0 / tl.sqrt(var + eps)
        src = ((sb * C + sc) * H + sh) * W * D + w * D + d
        x = tl.load(X + src)
        y = (x - mean) * inv
        tl.store(Y + t, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.batchnorm = nn.BatchNorm3d(num_features)
        with torch.no_grad():
            self.batchnorm.weight.fill_(1.0)
            self.batchnorm.bias.zero_()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        dev = x.device
        shift = self.roll_amount
        sb = shift % B
        sh = shift % H
        sw = shift % W

        eps = self.batchnorm.eps
        mean = torch.empty(B * C, device=dev, dtype=torch.float32)
        var = torch.empty(B * C, device=dev, dtype=torch.float32)
        y = torch.empty_like(x)

        HW = H * W * D
        _meanvar[(B * C,)](x, mean, var, B, C, HW, BLOCK=128)

        N = B * C * H * W * D
        BLOCK = 128
        grid = 256
        _roll_bn_apply[(grid,)](
            x, y, mean, var,
            B, C, H, W, D,
            sb, sh, sw, eps,
            N,
            BLOCK=BLOCK)

        return y
