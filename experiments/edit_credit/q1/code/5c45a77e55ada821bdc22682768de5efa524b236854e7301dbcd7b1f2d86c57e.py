import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, o_ptr,
    B, C, H, W, OH, OW,
    PL, PR, PT, PB,
    X_STRIDE_B, X_STRIDE_C, X_STRIDE_H, X_STRIDE_W,
    O_STRIDE_B, O_STRIDE_C, O_STRIDE_H, O_STRIDE_W,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * OH * OW

    ob = offs // (C * OH * OW)
    r1 = offs % (C * OH * OW)
    oc = r1 // (OH * OW)
    r2 = r1 % (OH * OW)
    oh = r2 // OW
    ow = r2 % OW

    xh = oh - PT
    xw = ow - PL
    in_x = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W)

    val = tl.load(x_ptr + ob * X_STRIDE_B + oc * X_STRIDE_C
                  + xh * X_STRIDE_H + xw * X_STRIDE_W, mask=in_x, other=0.0)
    val = tl.where(val > 0.0, 1.0, tl.where(val < 0.0, -1.0, 0.0))
    val = tl.where(in_x, val, 0.0)

    tl.store(o_ptr + ob * O_STRIDE_B + oc * O_STRIDE_C
             + oh * O_STRIDE_H + ow * O_STRIDE_W, val, mask=offs < total)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        PL, PR, PT, PB = self.value
        OH = H + PT + PB
        OW = W + PL + PR
        o = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        total = B * C * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_sign_kernel[grid](
            x, o, B, C, H, W, OH, OW, PL, PR, PT, PB,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return o
