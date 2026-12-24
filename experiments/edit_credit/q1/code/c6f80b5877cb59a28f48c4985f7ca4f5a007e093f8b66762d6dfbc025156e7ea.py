import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(X, W, B, Y,
                  M, OC, OH, OW,
                  IC, H, Wd,
                  PAD, STRIDE,
                  N_OC_BLOCKS,
                  KH: tl.constexpr, KW: tl.constexpr,
                  BLK_IC: tl.constexpr, BLK_OC: tl.constexpr):
    pid_bw = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    pid_b = pid_bw // N_OC_BLOCKS
    pid_oc = pid_bw % N_OC_BLOCKS

    oc0 = pid_oc * BLK_OC
    oh = pid_h
    ow = pid_w

    oc = oc0 + tl.arange(0, BLK_OC)
    ic = tl.arange(0, BLK_IC)

    acc = tl.zeros((BLK_OC,), dtype=X.dtype.element_ty)

    for kh in tl.static_range(KH):
        tmp_h = oh + PAD - kh
        if tmp_h % STRIDE == 0 and tmp_h >= 0:
            ih = tmp_h // STRIDE
            if ih < H:
                for kw in tl.static_range(KW):
                    tmp_w = ow + PAD - kw
                    if tmp_w % STRIDE == 0 and tmp_w >= 0:
                        iw = tmp_w // STRIDE
                        if iw < Wd:
                            for ic0 in range(0, IC, BLK_IC):
                                icc = ic0 + ic
                                x_off = pid_b * M + icc * (H * Wd) + ih * Wd + iw
                                x = tl.load(X + x_off)
                                w_off = oc[None, :] * (IC * KH * KW) + icc[:, None] * (KH * KW) + kh * KW + kw
                                w = tl.load(W + w_off)
                                acc += tl.sum(x[:, None] * w, axis=0)

    bias = tl.load(B + oc)
    acc += bias
    acc = -acc

    y_off = pid_b * (OC * OH * OW) + oc * (OH * OW) + oh * OW + ow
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

        M = H * W
        y = torch.empty((B, OC, OH, OW), device=x.device, dtype=x.dtype)

        BLK_IC = 64
        BLK_OC = 32

        N_OC_BLOCKS = (OC + BLK_OC - 1) // BLK_OC
        grid = (B * N_OC_BLOCKS, OH, OW)
        _convT_kernel[grid](x, self.weight, self.bias_param, y,
                            M, OC, OH, OW,
                            IC, H, W,
                            PAD, KS,
                            N_OC_BLOCKS,
                            KH=KH, KW=KW,
                            BLK_IC=BLK_IC, BLK_OC=BLK_OC)
        return y
