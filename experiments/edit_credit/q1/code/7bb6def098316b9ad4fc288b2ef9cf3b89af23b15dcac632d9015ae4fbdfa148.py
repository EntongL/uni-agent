import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_neg_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    H, W, Hout, Wout,
    C_in, C_out, Kh, Kw,
    sh, sw, ph, pw,
    HAS_BIAS: tl.constexpr,
    KHC: tl.constexpr, KWC: tl.constexpr,
):
    # Fully-vectorized gather-style convTranspose2d, one program per (b,co,oh,ow).
    #   out[b,co,oh,ow] = sum_{ci,ki,kj} w[co,ci,ki,kj] *
    #       x[b,ci,(oh+ph-ki)//sh,(ow+pw-kj)//sw]   (0 unless divisible by sh/sw)
    #   + bias[co];   y = -out.
    # Vector lanes = [C_in, K_h] = BLOCK (1024 here); kj is a small (4) loop.
    ci = tl.arange(0, C_in)
    krc = tl.arange(0, KHC)

    b = tl.program_id(0)
    co = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # Source input-row per kernel-row ki (scalar hi -> broadcast [C_in,KHC]).
    hi = (oh + ph - krc) // sh                       # [KHC]
    hok = ((oh + ph - krc) % sh) == 0                # [KHC]
    hi = tl.where(hok, hi, -1)                       # [KHC]
    hi2 = tl.broadcast_to(hi[None, :], (C_in, KHC))  # [C_in,KHC]
    hok2 = tl.broadcast_to(hok[None, :], (C_in, KHC))
    rowbase = (b * C_in + ci[:, None]) * H * W + hi2 * W   # [C_in,KHC]
    wbase = (co * C_in + ci[:, None]) * Kh * Kw + krc[None, :] * Kw  # [C_in,KHC]

    acc = tl.zeros((C_in, KHC), dtype=x_ptr.dtype.element_ty)
    for kj in tl.range(0, KWC):
        wj = (ow + pw - kj) // sw
        wok = ((ow + pw - kj) % sw) == 0
        if wok:
            xv = tl.load(x_ptr + rowbase + wj,
                         mask=(hi2 >= 0) & (hi2 < H) & (wj >= 0) & (wj < W) & hok2,
                         other=0.0)
            wk = tl.load(w_ptr + wbase + kj)
            acc += xv * wk

    val = tl.sum(acc, axis=0)
    if HAS_BIAS:
        val += tl.load(b_ptr + co)
    tl.store(y_ptr + (((b * C_out + co) * Hout) + oh) * Wout + ow, -val)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
            bias=bias,
        )
        self.C_in = in_channels
        self.C_out = out_channels
        self.Kh = kernel_size
        self.Kw = kernel_size
        self.sh = stride
        self.sw = stride
        self.ph = padding
        self.pw = padding
        self.has_bias = bias

    def forward(self, x):
        B, C_in, H, W = x.shape
        C_out = self.C_out
        Kh, Kw = self.Kh, self.Kw
        sh, sw = self.sh, self.sw
        ph, pw = self.ph, self.pw

        Hout = (H - 1) * sh - 2 * ph + Kh
        Wout = (W - 1) * sw - 2 * pw + Kw

        w = self.conv_transpose.weight.detach().contiguous()
        if self.has_bias:
            b = self.conv_transpose.bias.detach().contiguous()
        else:
            b = x.new_zeros(1)

        y = torch.empty((B, C_out, Hout, Wout), device=x.device, dtype=x.dtype)

        # Fixed grid of 65536 programs; each handles one (b,co,oh,ow) tile.
        grid = (B, C_out, Hout, Wout)
        _convT_neg_kernel[grid](
            x, w, b, y,
            H, W, Hout, Wout,
            C_in, C_out, Kh, Kw,
            sh, sw, ph, pw,
            self.has_bias,
            KHC=Kh, KWC=Kw,
        )
        return y
