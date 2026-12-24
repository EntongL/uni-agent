import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused:  PReLU(x, weight)   followed by   L2-normalize along dim=1 (channels)
#
#   y[b,c,h,w]   = prelu(x[b,c,h,w], weight[c])
#   out[b,c,h,w] = y[b,c,h,w] / ( sqrt(C) * ||y_bhw||_2 )
#
# Each program handles one (b, h, w) column of C values.  The (C, H, W) tensor
# is viewed as (H, C) at a fixed (b, w):  offset(i, c) = ((b*C + i)*Wd + w) + c
# with (i, c) strides (Wd, 1), so a 2D block load of shape (BH, BC) covers the
# whole column in one load.  The per-(b,h,w) L2 norm is the sum over the channel
# axis (axis 1); the sqrt(C) factor is folded into the store-time scalar, so the
# norm itself is computed once per (b, h, w).  weight[c] is a small per-channel
# vector loaded directly (no pre-materialised broadcast tensor).
# ---------------------------------------------------------------------------


@triton.jit
def _fused_prelu_norm_kernel(
    X, W, Out,
    C, H, Wd,
    BH: tl.constexpr,
    BC: tl.constexpr,
):
    b = tl.program_id(0)
    w = tl.program_id(1)

    offs_h = tl.arange(0, BH)
    offs_c = tl.arange(0, BC)

    base = X + (b * C * H + w)
    off2d = offs_h[:, None] * Wd + offs_c[None, :]
    m2d = (offs_h[:, None] < H) & (offs_c[None, :] < C)

    x = tl.load(base + off2d, mask=m2d, other=0.0).to(tl.float32)
    wv = tl.load(W + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)

    pos = tl.maximum(x, 0.0)
    neg = tl.maximum(-x, 0.0)
    y = pos + (wv[None, :] * neg)

    acc = tl.sum(tl.sum(y * y, axis=1), axis=0)
    denom = tl.sqrt(C.to(tl.float32)) * tl.sqrt(acc)

    obase = Out + (b * C * H + w)
    yd = y / denom
    tl.store(obase + off2d, yd, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        weight = self.prelu.weight  # shape (num_parameters,)
        B, C, H, Wd = x.shape
        out = torch.empty_like(x)

        BH = max(triton.next_power_of_2(H), 16)
        BC = max(triton.next_power_of_2(C), 16)
        grid = (B, Wd)
        _fused_prelu_norm_kernel[grid](
            x, weight, out,
            C, H, Wd,
            BH=BH, BC=BC,
        )
        return out
