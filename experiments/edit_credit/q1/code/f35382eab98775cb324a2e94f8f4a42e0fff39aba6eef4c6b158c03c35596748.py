import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(X, W, B, Y,
                  H, Wd, OH, OW, OC,
                  PAD, STRIDE,
                  N_OC_BLOCKS,
                  IC: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                  BLK_H: tl.constexpr, BLK_W: tl.constexpr,
                  BLK_OC: tl.constexpr, BLK_IC: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    pid_b = pid0 // N_OC_BLOCKS
    pid_oc = pid0 % N_OC_BLOCKS

    oh0 = pid1 * BLK_H
    ow0 = pid2 * BLK_W

    oc = pid_oc * BLK_OC + tl.arange(0, BLK_OC)
    hh = tl.arange(0, BLK_H)
    ww = tl.arange(0, BLK_W)

    oh = oh0 + hh  # (BLK_H,)
    ow = ow0 + ww  # (BLK_W,)

    acc = tl.zeros((BLK_OC, BLK_H, BLK_W), dtype=X.dtype.element_ty)

    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            tmp_h = oh[:, None] + PAD - kh  # (BLK_H, 1)
            tmp_w = ow[None, :] + PAD - kw  # (1, BLK_W)

            valid_h = (tmp_h % STRIDE == 0) & (tmp_h >= 0) & (tmp_h // STRIDE < H)
            valid_w = (tmp_w % STRIDE == 0) & (tmp_w >= 0) & (tmp_w // STRIDE < Wd)

            ih = tmp_h // STRIDE  # (BLK_H, 1)
            iw = tmp_w // STRIDE  # (1, BLK_W)

            valid = valid_h & valid_w  # (BLK_H, BLK_W)

            # Loop over IC in chunks
            for ic0 in tl.static_range(0, IC, BLK_IC):
                ic = ic0 + tl.arange(0, BLK_IC)

                # x[b, ic, ih, iw]: (BLK_IC, BLK_H, BLK_W)
                x_off = pid_b * (IC * H * Wd) + ic[:, None, None] * (H * Wd) + ih * Wd + iw
                x = tl.load(X + x_off, mask=valid[None, :, :], other=0.0)  # (BLK_IC, BLK_H, BLK_W)

                # w[oc, ic, kh, kw]: (BLK_OC, BLK_IC)
                w_off = oc[:, None] * (IC * KH * KW) + ic[None, :] * (KH * KW) + kh * KW + kw
                w = tl.load(W + w_off)  # (BLK_OC, BLK_IC)

                # acc[oc, h, w] += sum_ic x[ic, h, w] * w[oc, ic]
                # (BLK_OC, BLK_IC, BLK_H, BLK_W)
                prod = w[:, :, None, None] * x[None, :, :, :]
                acc += tl.sum(prod, axis=1)  # (BLK_OC, BLK_H, BLK_W)

    bias = tl.load(B + oc)
    acc += bias[:, None, None]
    acc = -acc

    y_off = pid_b * (OC * OH * OW) + oc[:, None, None] * (OH * OW) + (oh0 + hh)[None, :, None] * OW + (ow0 + ww)[None, None, :]
    tl.store(Y + y_off, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias

        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.02)
        self.bias_param = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        OC = self.out_channels
        IC = self.in_channels
        KC = self.kernel_size
        KS = self.stride
        PAD = self.padding
        KH = KC
        KW = KC

        OH = (H - 1) * KS + 2 * PAD - (KC - 1) + 1 + self.output_padding
        OW = (W - 1) * KS + 2 * PAD - (KC - 1) + 1 + self.output_padding

        y = torch.empty((B, OC, OH, OW), device=x.device, dtype=x.dtype)

        BLK_H = 4
        BLK_W = 4
        BLK_OC = 32
        BLK_IC = 16

        N_OC_BLOCKS = (OC + BLK_OC - 1) // BLK_OC
        N_H = OH // BLK_H
        N_W = OW // BLK_W

        grid = (B * N_OC_BLOCKS, N_H, N_W)
        _convT_kernel[grid](x, self.weight, self.bias_param, y,
                            H, W, OH, OW, OC,
                            PAD, KS,
                            N_OC_BLOCKS,
                            IC=IC, KH=KH, KW=KW,
                            BLK_H=BLK_H, BLK_W=BLK_W,
                            BLK_OC=BLK_OC, BLK_IC=BLK_IC)
        return y
