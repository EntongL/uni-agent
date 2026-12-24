import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (Model.forward):
#   x = GLU(dim=1)(x)     # split in_features along dim1 into two halves C=F//2;
#                         #   out[n,c,h,w] = X[n,c,h,w] * sigmoid(X[n,c+C,h,w])
#   x = abs(x)
#   x = x + bias          # bias shape (C,1,1), broadcast over (h,w)
#
# Fused elementwise over the OUTPUT tensor O of shape (N, C, H, W).
# Flat OUTPUT index i encodes idx = ((n*C + c)*HW + s):
#   s = i % HW ; t = i // HW ; c = t % C ; n = t // C
# Reads the two GLU halves from X and bias[c]; HW and C are powers of two here.


@triton.jit
def _glu_abs_bias_fuse(
    Xp,                 # flat input (N*F*HW) contiguous float32
    Bp,                 # flat bias (C,)
    Op,                 # flat out  (N*C*HW) contiguous float32
    HW: tl.constexpr,   # spatial elems H*W
    C: tl.constexpr,    # in_features // 2
    TOTAL,              # N*C*HW
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < TOTAL

    s = offs % HW
    t = offs // HW
    cc = t % C
    n = t // C

    Fa = (n * (2 * C) + cc) * HW + s                 # X[n, c,   s]
    Fb = (n * (2 * C) + (cc + C)) * HW + s           # X[n, c+C, s]

    aa = tl.load(Xp + Fa, mask=mask)
    bb = tl.load(Xp + Fb, mask=mask)

    sig = tl.sigmoid(bb.to(tl.float32))
    g = aa * sig
    ab = tl.abs(g)
    bv = tl.load(Bp + cc, mask=mask)
    res = ab + bv.to(ab.dtype)

    tl.store(Op + offs, res, mask=mask)


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        xf = x.contiguous()
        N, F, H, W = xf.shape
        HW = H * W
        C = F // 2
        total = N * C * HW
        O = torch.empty((N, C, HW), device=x.device, dtype=x.dtype)
        bias_flat = self.bias.reshape(C)

        BLK = 1024
        grid = (_cdiv(total, BLK),)
        _glu_abs_bias_fuse[grid](xf, bias_flat, O, HW, C, total, BLK)
        return O.view(N, C, H, W)
