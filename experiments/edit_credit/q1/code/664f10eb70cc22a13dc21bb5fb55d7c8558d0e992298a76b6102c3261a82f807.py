import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (reference Model.forward):
#   x : (B, C, H, W) contiguous fp32, C = 2*C2   (HW = H*W contiguous spatial tail)
#   glu = nn.GLU(dim=1):  OUT[b, o, h, w] = X[b, o, h, w] * sigmoid(X[b, o + C2, h, w])
#   OUT = abs(glu(X)) + bias[o]     bias shape (C2, 1, 1), broadcast over the HW tail
#   return OUT : (B, C2, HW)
#
# Structured 2D grid (b, o). For FIXED (b, o) the HW-length tail is contiguous in
# memory for X-left, X-right and OUT, and bias[o] is a per-program scalar. The tail
# needs NO integer div/mod: base pointers come from mul/add and the contiguous tail
# is walked with only additions, masked to HW. Host launch derives the (always-valid)
# power-of-two vector width from HW with a single expression -- no min()/max().


@triton.jit
def _glu_abs_bias_fused(
    X,          # *fp32 (B, C, HW) contiguous, C = 2*C2
    BIAS,       # *fp32 (C2,) flattened bias
    OUT,        # *fp32 (B, C2, HW) contiguous
    HW,         # int : H*W contiguous spatial tail length
    C2,         # int : C // 2
    TILE_HW: tl.constexpr,
):
    pb = tl.program_id(0)          # batch index b
    po = tl.program_id(1)          # gate channel index o in [0, C2)

    # Per-program contiguous bases (pure mul/add; C = 2*C2).
    xb_l = pb * (2 * C2 * HW) + po * HW        # X[b, o,     0]
    xb_r = xb_l + C2 * HW                       # X[b, o+C2,  0]
    ob   = pb * (C2 * HW) + po * HW             # OUT[b, o,   0]

    bv = tl.load(BIAS + po)                     # scalar, broadcast over HW

    offs = tl.arange(0, TILE_HW)
    for s0 in tl.range(0, HW, TILE_HW):
        k = s0 + offs
        m = k < HW
        left = tl.load(X + xb_l + k, mask=m, other=0.0)
        gw = tl.load(X + xb_r + k, mask=m, other=0.0)
        tl.store(OUT + ob + k, tl.abs(left * tl.sigmoid(gw)) + bv, mask=m)


class ModelNew(nn.Module):
    # Mirror reference constructor attribute-for-attribute (same names, same
    # torch.randn(bias_shape)) so KernelGYM weight-sync / identical-seed paths both
    # yield matching bias values between Model and ModelNew.
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.in_features = in_features
        self.C2 = in_features // 2
        self.bias_shape = tuple(bias_shape)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        C2 = self.C2
        HW = H * W
        x = x.contiguous()
        out4 = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)
        out2 = out4.view(B, C2, HW)
        bias1d = self.bias.reshape(C2).contiguous()   # (C2,1,1) -> (C2,)

        # Largest power of two <= HW: widest valid vector for a single contiguous
        # pass when HW is itself a power of two; in-kernel mask `k < HW` + range loop
        # keep it exact for every HW >= 1. Single expression, no min()/max().
        TILE_HW = 1 << (HW.bit_length() - 1)

        grid = (B, C2)
        _glu_abs_bias_fused[grid](
            x, bias1d, out2,
            HW, C2,
            TILE_HW=int(TILE_HW),
        )
        return out4
