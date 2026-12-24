import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.py):
#     x = nn.GLU(dim=1)(x)          # x[b,c,hw] * sigmoid(x[b,c+C,hw]),  c in [0,C)
#     x = torch.abs(x)
#     x = x + bias                  # bias shape (C,1,1) broadcast over hw
#
# Shapes:  X : (B, F, H, W) contiguous, F = 2*C ;  out : (B, C, H, W)
# Let HW = H*W (flattened trailing spatial dims).  X rows of length HW indexed by
#   X_flat[(b*F + cc)*HW + hw] , cc in [0, F).
# Output element for channel c in [0,C):
#   out[b,c,hw] = abs( X_flat[(b*F+c)*HW+hw] * sigmoid(X_flat[(b*F+c+C)*HW+hw]) ) + bias[c]
#
# Decompose flat OUTPUT linear index i in [0, B*C*HW):
#   hw = i % HW ; bc_lin = i // HW ; c = bc_lin % C ; b = bc_lin // C
# (HW, C, B are powers of two for this episode so div/mod stay exact & cheap.)
# ---------------------------------------------------------------------------


@triton.jit
def _glu_abs_bias_gather(xp, biasp, op,
                         HW, C, NOUT,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < NOUT

    hw     = offs % HW
    bc_lin = offs // HW
    c      = bc_lin % C
    b      = bc_lin // C

    twoC = 2 * C
    lin_first  = ((b * twoC + c)        * HW) + hw
    lin_second = ((b * twoC + (c + C))  * HW) + hw

    x_a = tl.load(xp + lin_first,  mask=valid, other=0.0)
    x_b = tl.load(xp + lin_second, mask=valid, other=0.0)
    bv  = tl.load(biasp + c,       mask=valid, other=0.0)

    y = x_a * tl.sigmoid(x_b)
    y = tl.abs(y) + bv

    tl.store(op + offs, y, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        C = F // 2
        HW = H * W
        NOUT = B * C * HW

        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        nprog = (NOUT + BLOCK_SIZE - 1) // BLOCK_SIZE   # == B*C*ceil(HW/BLOCK) tiles

        _glu_abs_bias_gather[(nprog,)](
            x, self.bias, out,
            HW, C, NOUT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
