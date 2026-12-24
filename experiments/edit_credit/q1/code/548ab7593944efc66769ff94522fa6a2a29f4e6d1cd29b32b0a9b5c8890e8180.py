import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(X, W, B, Y,
                  H, Wd, OH, OW, OC, NTILE,
                  PAD, STRIDE,
                  IC: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                  BLK_OC: tl.constexpr):
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)

    oc = tl.arange(0, BLK_OC)
    ic = tl.arange(0, IC)

    # Fixed grid; loop spatial tiles with the strided partition pattern.
    for s in tl.range(pid0, NTILE, nprog):
        ow = s % OW
        oh = (s // OW) % OH
        b = s // (OH * OW)

        acc = tl.zeros((BLK_OC,), dtype=X.dtype.element_ty)

        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                w_off = oc[:, None] * (IC * KH * KW) + ic[None, :] * (KH * KW) + kh * KW + kw
                w = tl.load(W + w_off)  # (BLK_OC, IC)

                tmp_h = oh + PAD - kh
                tmp_w = ow + PAD - kw
                h_ok = (tmp_h % STRIDE == 0)
                if h_ok:
                    if tmp_h >= 0:
                        ih = tmp_h // STRIDE
                        w_ok = (tmp_w % STRIDE == 0)
                        if w_ok:
                            if tmp_w >= 0:
                                iw = tmp_w // STRIDE
                                if ih < H:
                                    if iw < Wd:
                                        x_off = b * (IC * H * Wd) + ic * (H * Wd) + ih * Wd + iw
                                        x = tl.load(X + x_off)  # (IC,)
                                        acc += tl.sum(x[None, :] * w, axis=1)  # (BLK_OC,)

        bias = tl.load(B + oc)
        acc += bias
        acc = -acc

        y_off = b * (OC * OH * OW) + oc * (OH * OW) + oh * OW + ow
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

        BLK_OC = 32
        assert OC <= BLK_OC, "OC must fit in one output block for this kernel"

        NTILE = B * OH * OW
        grid = (256,)  # fixed grid; tiles looped via tl.num_programs(0)
        _convT_kernel[grid](x, self.weight, self.bias_param, y,
                            H, W, OH, OW, OC, NTILE,
                            PAD, KS,
                            IC=IC, KH=KH, KW=KW,
                            BLK_OC=BLK_OC)
        return y
