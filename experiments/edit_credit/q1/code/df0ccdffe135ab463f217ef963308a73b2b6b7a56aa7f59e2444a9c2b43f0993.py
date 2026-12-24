import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(X, W, B, Y,
                  IC, H, Wd, OH, OW, OC,
                  PAD, STRIDE,
                  N_OC_BLOCKS,
                  KH: tl.constexpr, KW: tl.constexpr,
                  BLK_H: tl.constexpr, BLK_W: tl.constexpr,
                  BLK_OC: tl.constexpr):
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
    ic = tl.arange(0, IC)

    # output tile coords: (BLK_H, BLK_W)
    oh = oh0 + hh  # (BLK_H,)
    ow = ow0 + ww  # (BLK_W,)

    # acc: (BLK_OC, BLK_H, BLK_W)
    acc = tl.zeros((BLK_OC, BLK_H, BLK_W), dtype=X.dtype.element_ty)

    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            # For each output pixel (oh_i, ow_j), check if (kh,kw) is valid
            # ih = (oh + PAD - kh) // STRIDE, valid if (oh+PAD-kh) % STRIDE == 0 and >= 0
            # iw = (ow + PAD - kw) // STRIDE, valid if (ow+PAD-kw) % STRIDE == 0 and >= 0

            tmp_h = oh[:, None] + PAD - kh  # (BLK_H, 1)
            tmp_w = ow[None, :] + PAD - kw  # (1, BLK_W)

            valid_h = (tmp_h % STRIDE == 0) & (tmp_h >= 0) & (tmp_h < H * STRIDE)  # (BLK_H, 1)
            valid_w = (tmp_w % STRIDE == 0) & (tmp_w >= 0) & (tmp_w < Wd * STRIDE)  # (1, BLK_W)

            ih = tmp_h // STRIDE  # (BLK_H, 1)
            iw = tmp_w // STRIDE  # (1, BLK_W)

            valid = valid_h & valid_w  # (BLK_H, BLK_W)

            # Load x[b, ic, ih, iw] for all (ic, ih, iw)
            # x shape: [B, IC, H, W]
            # x_off = pid_b * (IC*H*Wd) + ic * (H*Wd) + ih * Wd + iw
            # ih: (BLK_H, 1), iw: (1, BLK_W), ic: (IC,)
            x_off = pid_b * (IC * H * Wd) + ic[:, None, None] * (H * Wd) + ih * Wd + iw
            # x_off shape: (IC, BLK_H, BLK_W)
            x = tl.load(X + x_off, mask=valid[None, :, :] & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd), other=0.0)

            # w shape: [OC, IC, KH, KW]
            # w[oc, ic, kh, kw] offset: oc*(IC*KH*KW) + ic*(KH*KW) + kh*KW + kw
            w_off = oc[None, :, None] * (IC * KH * KW) + ic[:, None, None] * (KH * KW) + kh * KW + kw
            # w_off shape: (IC, BLK_OC, 1) -> need (IC, BLK_OC)
            w = tl.load(W + w_off)  # (IC, BLK_OC)

            # acc[oc, h, w] += sum_ic x[ic, h, w] * w[ic, oc]
            # x: (IC, BLK_H, BLK_W), w: (IC, BLK_OC)
            # Need: sum over ic of x[ic,h,w] * w[ic,oc] -> (BLK_OC, BLK_H, BLK_W)
            # x[:, :, :] * w[:, :, None, None] -> (IC, BLK_OC, BLK_H, BLK_W)
            prod = x[None, :, :, :] * w[:, None, None, :]  # (BLK_OC, IC, BLK_H, BLK_W)
            acc += tl.sum(prod, axis=1)  # (BLK_OC, BLK_H, BLK_W)

    # Add bias and negate
    bias = tl.load(B + oc)  # (BLK_OC,)
    acc += bias[:, None, None]
    acc = -acc

    # Store: y[b, oc, oh, ow]
    # y_off = pid_b * (OC*OH*OW) + oc * (OH*OW) + oh * OW + ow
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

        N_OC_BLOCKS = (OC + BLK_OC - 1) // BLK_OC
        N_H = OH // BLK_H
        N_W = OW // BLK_W

        grid = (B * N_OC_BLOCKS, N_H, N_W)
        _convT_kernel[grid](x, self.weight, self.bias_param, y,
                            IC, H, W, OH, OW, OC,
                            PAD, KS,
                            N_OC_BLOCKS,
                            KH=KH, KW=KW,
                            BLK_H=BLK_H, BLK_W=BLK_W,
                            BLK_OC=BLK_OC)
        return y
