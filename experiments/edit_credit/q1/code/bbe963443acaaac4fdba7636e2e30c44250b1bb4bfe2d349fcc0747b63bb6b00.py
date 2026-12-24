import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(X, Out,
                              H_in, W_in,
                              H_out, W_out,
                              KH, KW,
                              BH, BW,
                              BLK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    c = tl.program_id(2)

    # base pointer for this (b,c)
    base = X + (b * H_in * W_in + c * H_in * W_in)
    out_base = Out + (b * H_out * W_out + c * H_out * W_out)

    # 2D block of output pixels
    offs_h = tl.arange(0, BLK)
    offs_w = tl.arange(0, BLK)
    out_h = (pid // BH) * BLK + offs_h
    out_w = (pid % BH) * BLK + offs_w

    oh_mask = out_h < H_out
    ow_mask = out_w < W_out

    acc = tl.full((BLK, BLK), float('-inf'), dtype=tl.float32)

    for kh in range(KH):
        for kw in range(KW):
            ih = out_h * KH + kh
            iw = out_w * KW + kw
            valid = (ih < H_in) & (iw < W_in) & (oh_mask[:, None]) & (ow_mask[None, :])
            ptr = base + (ih[:, None] * W_in + iw[None, :])
            val = tl.load(ptr, mask=valid, other=float('-inf'))
            acc = tl.maximum(acc, val)

    # LeakyReLU then ELU
    x = tl.where(acc < 0.0, acc * 0.01, acc)
    elu = tl.where(x >= 0.0, x, tl.exp(x) - 1.0)

    out_valid = oh_mask[:, None] & ow_mask[None, :]
    optr = out_base + (out_h[:, None] * W_out + out_w[None, :])
    tl.store(optr, elu, mask=out_valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kernel_size
        Ho = (H - kh) // kh + 1
        Wo = (W - kw) // kw + 1
        x = x.contiguous()
        out = torch.empty((B, C, Ho, Wo), dtype=x.dtype, device=x.device)
        BLK = 16
        BH = triton.cdiv(Ho, BLK)
        BW = triton.cdiv(Wo, BLK)
        grid = (BH * BW, B, C)
        _maxpool_leaky_elu_kernel[grid](x, out, H, W, Ho, Wo, kh, kw, BH, BW, BLK=BLK)
        return out
