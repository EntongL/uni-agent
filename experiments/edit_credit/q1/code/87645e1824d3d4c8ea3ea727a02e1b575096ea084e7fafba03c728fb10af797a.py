import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_conv_kernel(X, W, B, OUT,
                     N, IC, OC, H, Wd,
                     KH, KW, SH, SW, PH, PW,
                     HAS_BIAS: tl.constexpr,
                     BLOCK_N: tl.constexpr,
                     BLOCK_R: tl.constexpr):
    # Single-kernel im2col GEMM:  out[n,oc,oh,ow] = bias[oc] + sum_{ic,kh,kw} w[oc,ic,kh,kw]*log(x[n,ic,oh*SH-PH+kh, ow*SW-PW+kw])
    # The reduction index t = ((ic*KW + kw)*KH + kh) is affine in the 2D loop index q=(ic,kh) and the kw tile r,
    # so the whole contraction is a single 2D reduction (q, r). No 3D loop, no scalar loop, one launch.
    pid = tl.program_id(0)
    total = N * H * Wd
    for p in tl.range(pid, total, tl.num_programs(0)):
        n = p // (H * Wd)
        rem = p % (H * Wd)
        oh = rem // Wd
        ow = rem % Wd

        oc = tl.arange(0, BLOCK_N)
        oc_mask = oc < OC
        q = tl.arange(0, IC * KH)          # q = ic * KH + kh
        r = tl.arange(0, BLOCK_R)          # kw tile (KW is a power of two)

        ic = q // KH
        kh = q % KH
        ih = oh * SH - PH + kh
        iw = ow * SW - PW + r
        x_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)

        # load X[n, ic, ih, iw] -> [q, r]  (log computed inline)
        x = tl.load(X + ((n * IC + ic) * H + ih) * Wd + iw,
                    mask=x_mask[:, None], other=0.0)
        a = tl.log(x + 1e-38)

        # load W[oc, ic, kh, kw] -> [BLOCK_N, q, r]
        w = tl.load(W + ((oc[:, None, None] * IC + ic[None, :, None]) * KH + kh[None, :, None]) * KW + r[None, None, :],
                    mask=oc_mask[:, None, None], other=0.0)

        # full contraction over q and r
        out = tl.sum(w * a[None, :, :], axis=(1, 2))

        if HAS_BIAS:
            bias = tl.load(B + oc, mask=oc_mask, other=0.0)
            out += bias

        tl.store(OUT + (n * OC + oc) * (H * Wd) + rem, out, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.has_bias = bias
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        N, IC, H, Wd = x.shape
        OC = self.out_channels
        KH, KW = self.kernel_size
        SH = SW = self.stride
        PH, PW = self.padding

        out = torch.empty((N, OC, H, Wd), device=x.device, dtype=torch.float32)
        grid = (256,)
        _log_conv_kernel[grid](
            x, self.conv2d.weight, self.conv2d.bias, out,
            N, IC, OC, H, Wd, KH, KW, SH, SW, PH, PW,
            HAS_BIAS=self.has_bias, BLOCK_N=64, BLOCK_R=KW,
        )
        return out
