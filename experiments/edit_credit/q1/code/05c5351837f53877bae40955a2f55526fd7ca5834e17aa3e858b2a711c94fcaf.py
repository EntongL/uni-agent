import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(X, Y, G, B, HW, C, eps, C_OFF, BLOCK: tl.constexpr):
    # each program handles one (n, c) spatial row (HW contiguous elements).
    # grid covers n in [0,N), c in [C_OFF, C_OFF+CC); addresses stay contiguous.
    pid = tl.program_id(0)
    n = pid // C
    c = (pid % C) + C_OFF
    base = (n.to(tl.int64) * C + c) * HW

    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    vals = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sum(vals, 0)
    sq = tl.sum(vals * vals, 0)
    hw_f = tl.cast(HW, tl.float32)
    mean = s / hw_f
    var = sq / hw_f - mean * mean
    std = tl.sqrt(var + eps)
    rstd = 1.0 / std
    m = tl.load(G + c)
    b = tl.load(B + c)
    y = (vals - mean) * rstd
    y = y.to(X.dtype.element_ty)
    y = y.to(tl.float32) * m + b
    tl.store(Y + base + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        if not self.affine:
            return x
        x = x.contiguous()
        N = x.shape[0]
        C = x.shape[1]
        hw = int(x.numel() // (N * C))
        out = torch.empty_like(x)
        eps = self.eps
        g = self.weight
        b = self.bias
        block = triton.next_power_of_2(hw)
        if block < 16:
            block = 16

        cmax = 65535 // N
        if cmax > C:
            cmax = C
        if cmax < 1:
            cmax = 1
        c0 = 0
        while c0 < C:
            cc = cmax
            if c0 + cc > C:
                cc = C - c0
            _gn_kernel[(N * cc,)](x, out, g, b, hw, cc, eps, c0, BLOCK=block)
            c0 += cc
        return out
