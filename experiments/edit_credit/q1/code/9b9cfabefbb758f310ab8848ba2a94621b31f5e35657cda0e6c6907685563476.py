import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_eval_kernel(
    X, OUT, BN_WEIGHT, BN_BIAS, BN_RUNNING_MEAN, BN_RUNNING_VAR,
    B, C, H, W, D, HW,
    sH, sW, sD, sC, sB,
    shiftB, shiftH, shiftW, shiftD,
    eps,
):
    bcd = tl.program_id(0)
    hw = tl.program_id(1)
    b = bcd // C
    c = bcd - b * C

    hh = (hw + shiftH) % H
    hw_ = (hw + shiftW) % W
    hd = ((hw + shiftD) % HW) % D
    hb = (b + shiftB) % B

    vals = tl.load(X + hb * sB + c * sC + hh * sH + hw_ * sW + hd * sD).to(tl.float32)

    w = tl.load(BN_WEIGHT + c).to(tl.float32)
    bias = tl.load(BN_BIAS + c).to(tl.float32)
    rm = tl.load(BN_RUNNING_MEAN + c).to(tl.float32)
    rv = tl.load(BN_RUNNING_VAR + c).to(tl.float32)

    out = (vals - rm) * (w * (1.0 / tl.sqrt(rv + eps))) + (bias - rm * w)

    tl.store(OUT + b * sB + c * sC + hh * sH + hw_ * sW + hd * sD, out.to(X.dtype.element_ty))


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
        HW = H * W * D

        out = torch.empty_like(x)

        grid = (B * C, HW)
        _roll_bn3d_eval_kernel[grid](
            x, out, bn.weight, bn.bias, bn.running_mean, bn.running_var,
            B, C, H, W, D, HW,
            H * W * D, W * D, D, C * H * W * D, B * C * H * W * D,
            shift, shift, shift, shift,
            eps,
        )
        return out
