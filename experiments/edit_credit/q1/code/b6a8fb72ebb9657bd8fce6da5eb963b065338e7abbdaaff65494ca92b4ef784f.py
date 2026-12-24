import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_eval_kernel(
    X, OUT, BN_WEIGHT, BN_BIAS, BN_RUNNING_MEAN, BN_RUNNING_VAR,
    B, C, H, W, D,
    sH, sW, sD, sC, sB,
    shiftB, shiftH, shiftW, shiftD,
    eps,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_d = tl.program_id(2)
    c = tl.program_id(3)
    b = tl.program_id(4)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    d0 = pid_d * BLOCK_D

    bh = h0 + tl.arange(0, BLOCK_H)
    bw = w0 + tl.arange(0, BLOCK_W)
    bd = d0 + tl.arange(0, BLOCK_D)

    hb = (b + shiftB) % B
    hh = (bh + shiftH) % H
    hw = (bw + shiftW) % W
    hd = (bd + shiftD) % D

    ptrs = (hb * sB + hh * sH + hw * sW + hd * sD) + c * sC
    vals = tl.load(X + ptrs).to(tl.float32)

    w = tl.load(BN_WEIGHT + c).to(tl.float32)
    bias = tl.load(BN_BIAS + c).to(tl.float32)
    rm = tl.load(BN_RUNNING_MEAN + c).to(tl.float32)
    rv = tl.load(BN_RUNNING_VAR + c).to(tl.float32)

    out = (vals - rm) * (w * (1.0 / tl.sqrt(rv + eps))) + (bias - rm * w)

    optrs = (b * sB + bh * sH + bw * sW + bd * sD) + c * sC
    tl.store(OUT + optrs, out.to(X.dtype.element_ty))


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

        out = torch.empty_like(x)

        BH = min(8, H)
        BW = min(8, W)
        BD = min(4, D)
        grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), triton.cdiv(D, BD), C, B)

        _roll_bn3d_eval_kernel[grid](
            x, out, bn.weight, bn.bias, bn.running_mean, bn.running_var,
            B, C, H, W, D,
            H * W * D, W * D, D, C * H * W * D, B * C * H * W * D,
            shift, shift, shift, shift,
            eps,
            BLOCK_H=BH, BLOCK_W=BW, BLOCK_D=BD,
        )
        return out
