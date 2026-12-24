import torch
import torch.nn as nn
import triton
import triton.language as tl


# nn.GLU(dim=1) then nn.Flatten(), fused.
#
#   x : (B, F, S)  C-contiguous,  F = 2 * F2
#   GLU(dim=1):  out[i, j, s] = sigmoid( x[i, j + F2, s] ) * x[i, j, s]
#                (the SECOND half of dim-1 is the sigmoid gate, the FIRST half
#                 is the value -- torch nn.GLU ordering, verified bit-exact
#                 against nn.Flatten(nn.GLU(dim=1)(x)).)
#   Flatten:     Y[i, j*S + s] = out[i, j, s]   ->  Y : (B, F2*S)
#
# One program per (i, j); tiles the S-length vector. Pure affine pointers.
@triton.jit
def _glu_flatten_fused(
    XP,            # *fp input  (B, F, S)
    YP,            # *fp output (B, F2*S)
    FS,            # i stride in X            = F  * S
    XF2OFF,        # gate offset within row   = F2 * S   (j+F2 slice)
    JS,            # j stride                 = S
    YFS,           # i stride in Y            = F2 * S
    NJ,            # = F2  (j slices per i)
    S,             # = S
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)                 # 0 .. B*NJ - 1
    i = pid // NJ
    j = pid - i * NJ

    iX = i * FS
    jX = j * JS
    iY = i * YFS

    VAL_BASE = XP + (iX + jX)              # x[i, j,     :]  (value half)
    GATE_BASE = VAL_BASE + XF2OFF          # x[i, j + F2, :] (sigmoid gate half)
    Y_BASE = YP + (iY + jX)                # Y[i, j*S + :]

    for st in tl.range(0, S, BLOCK_S):
        offs = st + tl.arange(0, BLOCK_S)
        m = offs < S
        val = tl.load(VAL_BASE + offs, mask=m, other=0.0)
        gate = tl.load(GATE_BASE + offs, mask=m, other=0.0)
        o = (1.0 / (1.0 + tl.exp(-gate))) * val
        tl.store(Y_BASE + offs, o, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self._in_features = int(in_features)

    def forward(self, x):
        xc = x.contiguous()
        shp = xc.shape
        B = int(shp[0]); F = int(shp[1]); S = int(shp[2])
        F2 = F // 2

        FS = F * S
        XF2OFF = F2 * S
        JS = S
        YFS = F2 * S

        BS = 128
        if S > BS:
            BS = triton.next_power_of_2(S)
        if BS < 16:
            BS = 16

        Y = torch.empty((B, F2 * S), device=xc.device, dtype=xc.dtype)
        _glu_flatten_fused[(B * F2,)](
            xc, Y,
            FS, XF2OFF, JS, YFS, F2, S,
            BLOCK_S=BS,
        )
        return Y


batch_size = 32
in_features = 64
seq_length = 128


def get_inputs():
    x = torch.randn(batch_size, in_features, seq_length)
    return [x]


def get_init_inputs():
    return [in_features]
