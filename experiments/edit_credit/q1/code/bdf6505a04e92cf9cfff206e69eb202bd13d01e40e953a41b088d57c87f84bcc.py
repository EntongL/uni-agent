import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (reference Model.forward):
#   x : (B, C, H, W) contiguous fp32, C = 2*C2
#   glu = nn.GLU(dim=1):  OUT[b, o, h, w] = X[b, o, h, w] * sigmoid(X[b, o + C2, h, w])
#   OUT = abs(glu(X)) + bias            bias shape (C2, 1, 1), broadcast over (H, W)
#   return OUT : (B, C2, H, W)
#
# Single fused elementwise Triton kernel over the flattened OUT positions.
# OUT contiguous strides: [C2*H*W, H*W, W, 1];  X contiguous strides: [C*H*W, H*W, W, 1] (C=2*C2).


@triton.jit
def _glu_abs_bias_fused(
    X,        # *fp32 (B, C, H, W) contiguous, C = 2*C2
    BIAS,     # *fp32 (C2,) flattened bias
    OUT,      # *fp32 (B, C2, H, W) contiguous
    total_out,  # B*C2*H*W
    C2, H, W,   # ints
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    HW = H * W

    offs = pid * TILE + tl.arange(0, TILE)
    valid = offs < total_out

    # Decompose flat OUT index i = ((b*C2 + o)*H + h)*W + w
    w = offs % W
    r1 = offs // W
    h = r1 % H
    r2 = r1 // H
    o = r2 % C2
    b = r2 // C2

    # OUT[b, o, h, w] linear = b*(C2*HW) + o*HW + h*W + w
    out_lin = b * (C2 * HW) + o * HW + h * W + w
    # X[b, o, h, w]     linear = b*(2*C2*HW) + o*HW      + h*W + w
    # X[b, o+C2, h, w]  linear = b*(2*C2*HW) + (o+C2)*HW + h*W + w
    xb = b * (2 * C2 * HW) + h * W + w

    left = tl.load(X + (xb + o * HW), mask=valid, other=0.0)
    right = tl.load(X + (xb + (o + C2) * HW), mask=valid, other=0.0)

    g = tl.abs(left * tl.sigmoid(right))
    bv = tl.load(BIAS + o, mask=valid, other=0.0)
    tl.store(OUT + out_lin, g + bv, mask=valid)


class ModelNew(nn.Module):
    # Mirror reference constructor attribute-for-attribute (same names, same
    # torch.randn(bias_shape)) so KernelGYM weight-sync / identical-seed paths
    # both yield matching bias values between Model and ModelNew.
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
        x = x.contiguous()
        total_out = B * C2 * H * W
        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)

        bias1d = self.bias.reshape(C2).contiguous()   # (C2,1,1) -> (C2,)

        # Vector tile wide enough for coalescing; keep grid well under 65535.
        # target ~ 16384 programs => TILE ~= total_out / 16384, rounded to pow2.
        TILE = triton.next_power_of_2(max(32, (total_out + 16383) // 16384))
        TILE = int(min(TILE, 8192))
        if total_out <= TILE:
            TILE = max(16, triton.next_power_of_2(total_out))
        grid0 = (total_out + TILE - 1) // TILE
        if grid0 > 60000:                      # extra safety vs grid ceiling
            TILE = int(triton.next_power_of_2(max(TILE, (total_out + 60000 - 1) // 60000)))
            grid0 = (total_out + TILE - 1) // TILE

        _glu_abs_bias_fused[(grid0,)](
            x, bias1d, out, total_out, C2, H, W,
            TILE=TILE,
        )
        return out
