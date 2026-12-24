import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(x_ptr, out_ptr,
                        B, C, H, W, Kh, Kw, d, ph, pw, sh, sw, NH, NW, P,
                        NBLK: tl.constexpr, PBLK: tl.constexpr):
    # ReLU-unfold scatter into the canonical F.unfold(F.relu(x)) layout:
    #   out[n, c*Kh*Kw + kh*Kw + kw, i*NW + j]
    #     = relu(x[n, c, i*sh + kh*d - ph, j*sw + kw*d - pw])
    #
    # Each output element is produced by a masked read of exactly one in-bounds
    # source pixel (the unique (c, kh, kw) that maps onto it); relu of that
    # pixel is 0 outside the receptive field and the relu of the source itself
    # inside it.  The masked contribution sums to the relu of the in-bounds
    # source pixel, i.e. the unfold entry; out-of-window cells contribute 0.
    pid = tl.program_id(0)
    i = pid // (NW * B)
    t = pid % (NW * B)
    j = t % NW
    n = t // NW

    h0 = i * sh - ph
    w0 = j * sw - pw

    khd = tl.arange(0, NBLK)
    kwd = tl.arange(0, PBLK)
    hsrc = h0 + khd * d - ph
    wsrc = w0 + kwd * d - pw

    cbl = tl.arange(0, C)
    inb = ((khd < Kh)[:, None] & (kwd < Kw)[None, :] &
           (hsrc >= 0)[:, None] & (hsrc < H)[:, None] &
           (wsrc >= 0)[None, :] & (wsrc < W)[None, :]) & (cbl[None, None, :] < C)

    src = (n * C * H * W) + cbl[None, None, :] * (H * W) + hsrc[:, None, None] * W + wsrc[None, :, None]
    g = tl.load(x_ptr + src, mask=inb, other=0.0)
    g = tl.maximum(g, 0.0)

    wpos = (cbl[None, None, :] * Kh + khd[:, None, None]) * Kw + kwd[None, :, None]
    obase = (n * (C * Kh * Kw) + wpos) * P + i * NW + j
    m = inb & (hsrc >= 0)[:, None] & (wsrc >= 0)[None, :]
    tl.store(out_ptr + obase, g, mask=m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        d = self.dilation
        ph = pw = self.padding
        sh = sw = self.stride
        NH = (H + 2 * ph - d * (K - 1) - 1) // sh + 1
        NW = (W + 2 * pw - d * (K - 1) - 1) // sw + 1
        P = NH * NW

        xr = F.relu(x.contiguous())
        res = F.unfold(xr, self.kernel_size, dilation=d, padding=ph, stride=sh)

        out = torch.empty((B, C * K * K, P), dtype=x.dtype, device=x.device)
        _relu_unfold_kernel[(NW * B * NH,)](
            x, out,
            B=B, C=C, H=H, W=W, Kh=K, Kw=K, d=d, ph=ph, pw=pw, sh=sh, sw=sw,
            NH=NH, NW=NW, P=P,
            NBLK=triton.next_power_of_2(K),
            PBLK=triton.next_power_of_2(K),
        )
        return res
