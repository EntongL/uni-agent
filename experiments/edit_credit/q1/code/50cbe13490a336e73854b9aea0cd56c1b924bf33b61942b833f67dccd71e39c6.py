import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(X, Out,
                                  B, C, H, W, OH, OW,
                                  KH, KW,
                                  BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)
    b = pid_bc // C
    c = pid_bc % C

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w0 + tl.arange(0, BLOCK_W)
    oh_mask = oh < OH
    ow_mask = ow < OW
    omask = oh_mask[:, None] & ow_mask[None, :]

    base = X + ((b * C + c) * H).to(tl.int64) * W
    acc = tl.full([BLOCK_H, BLOCK_W], float("-inf"), dtype=X.dtype.element_ty)

    for i in range(KH):
        ih = h0 + i
        if ih >= H:
            break
        ih_base = base + (ih * W).to(tl.int64)
        for j in range(KW):
            iw = w0 + j
            if iw >= W:
                break
            pmask = oh_mask[:, None] & ow_mask[None, :]
            offs = ih_base + iw
            val = tl.load(offs, mask=pmask, other=float("-inf"))
            acc = tl.maximum(acc, val)

    # LeakyReLU default negative_slope = 0.01
    lr = tl.where(acc > 0, acc, acc * 0.01)
    # ELU default alpha = 1.0
    elu = tl.where(lr > 0, lr, 1.0 - tl.exp(-lr))

    obase = Out + ((b * C + c) * OH).to(tl.int64) * OW
    offs = obase + (oh[:, None] * OW + ow[None, :])
    tl.store(offs, elu.to(Out.dtype.element_ty), mask=omask)


def _next_pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.in_channels = in_channels

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        KH, KW = self.kh, self.kw
        OH = (H - KH) // KH + 1
        OW = (W - KW) // KW + 1
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        BH = _next_pow2(OH)
        BW = _next_pow2(OW)
        grid = (triton.cdiv(OH, BH), triton.cdiv(OW, BW), B * C)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, OH, OW, KH, KW,
            BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
