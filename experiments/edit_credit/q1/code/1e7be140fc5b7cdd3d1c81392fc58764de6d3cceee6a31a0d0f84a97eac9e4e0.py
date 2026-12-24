import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cvt2d_neg_kernel(
    Xp, Wp, Bp, Op,
    IC, OC, IH, IW, OH, OW,
    KSIZE, KH, KW,
    STRIDE, PAD, OPAD,
    BLOCK_IC, BLOCK_OW,
):
    KSIZE = tl.constexpr(KSIZE)
    KH = tl.constexpr(KH)
    KW = tl.constexpr(KW)
    STRIDE = tl.constexpr(STRIDE)
    PAD = tl.constexpr(PAD)
    OPAD = tl.constexpr(OPAD)
    BLOCK_IC = tl.constexpr(BLOCK_IC)
    BLOCK_OW = tl.constexpr(BLOCK_OW)

    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    oh = pid_h * BLOCK_OW + tl.arange(0, BLOCK_OW)

    oc = tl.arange(0, OC)
    iw = oh - PAD
    ih = iw // STRIDE
    iw_rem = iw - ih * STRIDE

    out_valid = (iw >= 0) & (iw < OW) & (ih >= 0) & (ih < IH)

    acc = tl.zeros((OC, BLOCK_OW), dtype=tl.float32)

    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            ih2 = ih - kw
            iw2 = iw_rem - kh
            inb = out_valid & (ih2 >= 0) & (ih2 < IH) & (iw2 >= 0) & (iw2 < IW)

            for ic0 in tl.static_range(0, IC, BLOCK_IC):
                icb = ic0 + tl.arange(0, BLOCK_IC)
                wptr = Wp + (oc[:, None] * KSIZE + kh * KW + kw) * IC + icb[None, :]
                wp = tl.load(wptr)
                xptr = Xp + ((pid_n * IC + icb[:, None]) * IH + ih2[:, None] * IW + iw2[:, None])
                xp = tl.load(xptr, mask=inb[:, None], other=0.0)
                acc += tl.dot(wp, xp.to(wp.dtype), out_dtype=tl.float32)

    bias = tl.load(Bp + oc)
    acc += bias[:, None]

    optr = Op + ((pid_n * OC + oc[:, None]) * OH + ih[:, None]) * OW + iw[:, None]
    outv = -acc
    tl.store(optr, outv, mask=out_valid[None, :])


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
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias_param = nn.Parameter(torch.empty(out_channels))
        self._init_weights()

    def _init_weights(self):
        import math
        bound = math.sqrt(1.0 / (self.in_channels * self.kernel_size * self.kernel_size))
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            self.bias_param.zero_()

    def forward(self, x):
        N, IC, IH, IW = x.shape
        OC = self.out_channels
        KSIZE = self.kernel_size
        KH = KW = KSIZE
        S = self.stride
        P = self.padding
        OP = self.output_padding
        OH = (IH - 1) * S - 2 * P + KH + OP
        OW = (IW - 1) * S - 2 * P + KW + OP

        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias_param.contiguous()
        out = torch.empty((N, OC, OH, OW), dtype=x.dtype, device=x.device)

        BLOCK_OW = 32
        BLOCK_IC = 16
        grid = (N, triton.cdiv(OW, BLOCK_OW))
        _cvt2d_neg_kernel[grid](
            x, w, b, out,
            IC, OC, IH, IW, OH, OW,
            KSIZE, KH, KW,
            S, P, OP,
            BLOCK_IC, BLOCK_OW,
        )
        return out
