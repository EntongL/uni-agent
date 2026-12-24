import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(X, W, B, Y,
                  H, Wd, OH, OW, OC,
                  PAD, STRIDE,
                  IC: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                  BLK_OC: tl.constexpr, BOW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_wc = tl.program_id(2)

    oh = pid_h
    ow = pid_wc * BOW + tl.arange(0, BOW)
    ow_valid = ow < OW

    oc = tl.arange(0, BLK_OC)
    ic = tl.arange(0, IC)

    # acc[j, oc] for each ow-position j in the block.
    acc = tl.zeros((BOW, BLK_OC), dtype=X.dtype.element_ty)

    for kh in tl.static_range(KH):
        tmp_h = oh + PAD - kh
        h_div = (tmp_h % STRIDE == 0)
        if h_div:
            if tmp_h >= 0:
                ih = tmp_h // STRIDE
                if ih < H:
                    for kw in tl.static_range(KW):
                        tmp_w = ow + PAD - kw
                        w_div = (tmp_w % STRIDE == 0)
                        w_nonneg = (tmp_w >= 0)
                        iw = tmp_w // STRIDE
                        iw_ok = (iw < Wd)
                        valid = w_div & w_nonneg & iw_ok & ow_valid

                        # x[b, ic, ih, iw_j]: (BOW, IC)
                        x_off = pid_b * (IC * H * Wd) + ic[None, :] * (H * Wd) + ih * Wd + iw[:, None]
                        x = tl.load(X + x_off, mask=valid[:, None], other=0.0)  # (BOW, IC)

                        # w[oc, ic, kh, kw]: (BLK_OC, IC)
                        w_off = oc[:, None] * (IC * KH * KW) + ic[None, :] * (KH * KW) + kh * KW + kw
                        w = tl.load(W + w_off)  # (BLK_OC, IC)

                        # acc[j, oc] += sum_ic x[j, ic] * w[oc, ic]
                        acc += x @ tl.trans(w)  # (BOW, BLK_OC)

    bias = tl.load(B + oc)  # (BLK_OC,)
    acc += bias[None, :]
    acc = -acc  # (BOW, BLK_OC)

    # Y layout (B, OC, OH, OW). Store (BLK_OC, BOW) tile = trans(acc).
    y_off = pid_b * (OC * OH * OW) + oc[:, None] * (OH * OW) + oh * OW + ow[None, :]
    tl.store(Y + y_off, tl.trans(acc), mask=ow_valid[None, :])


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

        BLK_OC = 32
        assert OC <= BLK_OC, "OC must fit in one output block for this kernel"

        # 3D grid (B, OH, cdiv(OW, BOW)). Pick BOW so total programs <= 65535
        # while keeping BOW a power of two >= 32. No runtime tile loop ->
        # avoids the multi-buffer UB overflow on Ascend.
        BOW = 256
        chunks = (OW + BOW - 1) // BOW
        for cand in (32, 64, 128, 256):
            c = (OW + cand - 1) // cand
            if B * OH * c <= 65535:
                BOW = cand
                chunks = c
                break

        grid = (B, OH, chunks)
        _convT_kernel[grid](x, self.weight, self.bias_param, y,
                            H, W, OH, OW, OC,
                            PAD, KS,
                            IC=IC, KH=KH, KW=KW,
                            BLK_OC=BLK_OC, BOW=BOW)
        return y
