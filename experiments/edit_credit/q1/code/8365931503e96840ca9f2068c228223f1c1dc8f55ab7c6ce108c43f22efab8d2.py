import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_2d(
    X, OUT, BN_WEIGHT, BN_BIAS, BN_RUNNING_MEAN, BN_RUNNING_VAR,
    B, C, H, W, D,
    sH, sW, sD, sC, sB,
    shiftB, shiftH, shiftW, shiftD,
    eps,
    BLOCK_D: tl.constexpr,
):
    bcd = tl.program_id(0)
    hw = tl.program_id(1)
    b = bcd // C
    c = bcd - b * C

    h = hw // W
    w = hw - h * W

    dd = tl.arange(0, BLOCK_D)
    hd = (dd + shiftD) % D
    hh = (h + shiftH) % H
    hw_ = (w + shiftW) % W
    hb = (b + shiftB) % B

    vals = tl.load(X + hb * sB + c * sC + hh * sH + hw_ * sW + hd * sD).to(tl.float32)

    wv = tl.load(BN_WEIGHT + c).to(tl.float32)
    bv = tl.load(BN_BIAS + c).to(tl.float32)
    rm = tl.load(BN_RUNNING_MEAN + c).to(tl.float32)
    rv = tl.load(BN_RUNNING_VAR + c).to(tl.float32)

    outv = (vals - rm) * (wv * (1.0 / tl.sqrt(rv + eps))) + (bv - rm * wv)

    tl.store(OUT + b * sB + c * sC + hh * sH + hw_ * sW + hd * sD, outv.to(X.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        self.batchnorm.eval()
        x = x.contiguous()
        B, C, H, W, D = x.shape
        shift = self.roll_amount
        bn = self.batchnorm
        eps = bn.eps
        HW = H * W

        out = torch.empty_like(x)

        grid = (B * C, HW)
        _roll_bn3d_2d[grid](
            x, out, bn.weight, bn.bias, bn.running_mean, bn.running_var,
            B, C, H, W, D,
            H * W * D, W * D, D, C * H * W * D, B * C * H * W * D,
            shift, shift, shift, shift,
            eps,
            BLOCK_D=D,
        )
        return out
