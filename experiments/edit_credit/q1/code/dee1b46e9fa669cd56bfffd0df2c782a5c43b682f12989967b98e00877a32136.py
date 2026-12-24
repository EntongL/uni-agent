import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(X, Y, G, B, HW, C, eps, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % C
    ns = pid // C
    n = ns // S
    sub = ns % S
    base = (n.to(tl.int64) * C + c) * HW + sub * (HW // S)
    hw_f = tl.cast(HW, tl.float32)

    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    acc2 = tl.zeros((BLOCK,), tl.float32)
    for it in range((HW // S) // BLOCK):
        o = it * BLOCK + offs
        v = tl.load(X + base + o).to(tl.float32)
        acc += v
        acc2 += v * v

    mean = tl.sum(acc) / hw_f
    var = tl.sum(acc2) / hw_f - mean * mean
    std = tl.sqrt(var + eps)
    rstd = 1.0 / std
    m = tl.load(G + c)
    b = tl.load(B + c)

    for it in range((HW // S) // BLOCK):
        o = it * BLOCK + offs
        v = tl.load(X + base + o).to(tl.float32)
        y = (v - mean) * rstd
        y = y.to(X.dtype.element_ty)
        y = y.to(tl.float32) * m + b
        tl.store(Y + base + o, y.to(Y.dtype.element_ty))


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

        s = 1
        while s <= N and s <= hw and (N * C * s) > 65535:
            s += 1
        while N % s != 0 or hw % s != 0:
            s += 1
        per = hw // s
        block = max(16, triton.next_power_of_2(per))
        _groupnorm_kernel[(N * C * s,)](
            x, out, g, b, hw, C, eps, s,
            BLOCK=block,
        )
        return out
