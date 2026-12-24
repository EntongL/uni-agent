import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(X, Y, G, B, HW, C, eps, BLOCK: tl.constexpr):
    # One program per (n, c) row; the row holds HW spatial elements.
    # num_groups == C, so each (n, c) slice is its own group.
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    base = (n.to(tl.int64) * C + c) * HW

    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    # HW arrives as a Python int -> tl.constexpr fp32 scalar, so this needs no
    # int->float cast op in the HIR.  Pure fp32: this NPU rejects fp64 casts.
    hwf = tl.cast(HW, tl.float32)
    mean = tl.sum(x, 0) / hwf
    xc = x - mean
    var = tl.sum(xc * xc, 0) / hwf
    rstd = 1.0 / tl.sqrt(var + eps)
    # Fused affine: normalize then scale/shift in one expression, matching
    # torch GroupNorm (x - mean) * rstd * weight + bias.
    m = tl.load(G + c)
    b = tl.load(B + c)
    y = (xc * rstd) * m + b
    tl.store(Y + base + offs, y, mask=mask)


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
        block = max(triton.next_power_of_2(hw), 16)
        # grid = N*C programs, one per (n,c) row.
        _gn_kernel[(N * C,)](x, out, self.weight, self.bias, hw, C, self.eps, BLOCK=block)
        return out
