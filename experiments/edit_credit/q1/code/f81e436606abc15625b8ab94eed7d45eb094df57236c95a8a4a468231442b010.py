import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_leaky_pad_kernel(
    X, W, B, PadBias, Scratch, Out,
    N, C, H, Wd,
    OH, OW,
    R, S,
    pad_h, pad_w,
    neg_slope,
    num_out_ch,
    total,
    BM: tl.constexpr,
):
    start = tl.program_id(0)
    step = tl.num_programs(0)

    for pid in range(start, total, step):
        # pid encodes (n, oh, ow)
        ow = pid % OW
        tmp = pid // OW
        oh = tmp % OH
        n = tmp // OH

        xbase = X + n * (C * H * Wd)

        for oc in range(num_out_ch):
            acc = tl.zeros((BM,), dtype=tl.float32)
            for c in range(C):
                for r in range(R):
                    for s in range(S):
                        in_h = oh - pad_h + r
                        in_w = ow - pad_w + s
                        cols = in_w + tl.arange(0, BM)
                        valid = (in_h >= 0) & (in_h < H) & (cols >= 0) & (cols < Wd)
                        xptr = xbase + c * (H * Wd) + in_h * Wd + cols
                        xval = tl.load(xptr, mask=valid, other=0.0)
                        wptr = W + oc * (C * R * S) + c * (R * S) + r * S + s
                        wval = tl.load(wptr)
                        acc += xval * wval
            # conv bias
            bval = tl.load(B + oc)
            acc += bval
            # leaky relu
            act = tl.where(acc > 0, acc, neg_slope * acc)
            # store act row to scratch (row = n*OH*OW + oh*OW + ow)
            row = n * (OH * OW) + oh * OW + ow
            sptr = Scratch + row + tl.arange(0, BM)
            tl.store(sptr, act, mask=tl.arange(0, BM) < OW)
            # ConstantPad1d (0,1) along last dim (width), value 0.0, + bias
            pbval = tl.load(PadBias + oc)
            owp_base = n * (num_out_ch * OH * (OW + 1)) + oc * (OH * (OW + 1)) + oh * (OW + 1)
            for wt in range(0, OW + 1, BM):
                pw = wt + tl.arange(0, BM)
                src = pw - 1
                is_pad = pw == 0
                valid_src = (src >= 0) & (src < OW)
                av = tl.load(Scratch + row + src, mask=valid_src, other=0.0)
                val = tl.where(is_pad, 0.0, av) + pbval
                outmask = pw < OW + 1
                tl.store(Out + owp_base + pw, val.to(Out.dtype.element_ty), mask=outmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, bias_shape, negative_slope):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.negative_slope = negative_slope
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1]) * 0.05
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.pad_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, Wd = x.shape
        R, S = self.kernel_size
        pad_h, pad_w = self.padding
        num_out_ch = self.out_channels

        OH = H + 2 * pad_h - R + 1
        OW = Wd + 2 * pad_w - S + 1
        OWp = OW + 1

        out = torch.empty((N, num_out_ch, OH, OWp), device=x.device, dtype=x.dtype)
        scratch = torch.empty((N, OH, OW), device=x.device, dtype=torch.float32)

        total = N * OH * OW
        grid = (256,)
        _conv2d_leaky_pad_kernel[grid](
            x, self.weight, self.bias, self.pad_bias, scratch, out,
            N, C, H, Wd,
            OH, OW,
            R, S,
            pad_h, pad_w,
            self.negative_slope,
            num_out_ch,
            total,
            BM=OW,
            num_warps=4,
        )
        return out
