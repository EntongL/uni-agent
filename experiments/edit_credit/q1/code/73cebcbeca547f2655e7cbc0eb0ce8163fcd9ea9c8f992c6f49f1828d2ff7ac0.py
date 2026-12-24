import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_inplace_kernel(x_ptr, NUMEL, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < NUMEL
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(x_ptr + offs, tl.maximum(xv, 0.0), mask=m)


@triton.jit
def _unfold_kernel(
    x_ptr, out_ptr,
    C, H, W,
    kH, kW,
    padH, padW,
    strideH, strideW,
    NH, NW,
    NHNW,
    CW,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    h0 = tl.program_id(2)
    k2 = tl.program_id(3)

    i = k2 // kW
    j = k2 % kW

    h = h0 * BH + tl.arange(0, BH)[:, None]
    w = tl.arange(0, BW)[None, :]

    valid_w = w < W
    valid_h = h < H
    valid = valid_h & valid_w

    # read relu(x)[b, c, h, w]
    xoff = (b * C + c) * H * W + h * W + w
    xv = tl.load(x_ptr + xoff, mask=valid, other=0.0)

    # inverse unfold: src (h,w) -> out[i + nH*strideH - padH == h, j + nW*strideW - padW == w]
    numh = h + padH - i
    numw = w + padW - j
    div_h = (numh % strideH) == 0
    div_w = (numw % strideW) == 0
    nH = numh // strideH
    nW = numw // strideW
    in_h = (nH >= 0) & (nH < NH)
    in_w = (nW >= 0) & (nW < NW)
    msk = valid & div_h & div_w & in_h & in_w

    # out[b, c*K2 + k2, nH*NW + nW]
    K2 = kW * kH
    ooff = (b * (C * K2) + (c * K2 + k2)) * NHNW + nH * NW + nW
    tl.store(out_ptr + ooff, xv, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        kH = kW = int(self.kernel_size)
        dilH = dilW = int(self.dilation)
        padH = padW = int(self.padding)
        strideH = strideW = int(self.stride)

        # relu(x) in-place via a real Triton elementwise kernel.
        numel = int(x.numel())
        _relu_inplace_kernel[(triton.cdiv(numel, 256),)](x, numel, BLOCK_SIZE=256)

        NH = (H + 2 * padH - dilH * (kH - 1) - 1) // strideH + 1
        NW = (W + 2 * padW - dilW * (kW - 1) - 1) // strideW + 1
        K2 = kH * kW
        NHNW = NH * NW

        out = torch.zeros((B, C * K2, NHNW), device=x.device, dtype=x.dtype)

        BH = 8
        BW = triton.next_power_of_2(W)
        NHB = (H + BH - 1) // BH
        grid = (B, C, NHB, K2)
        _unfold_kernel[grid](
            x, out,
            C, H, W,
            kH, kW,
            padH, padW,
            strideH, strideW,
            NH, NW,
            NHNW,
            W,
            BH=BH, BW=BW,
        )
        return out


if __name__ == "__main__":
    pass
