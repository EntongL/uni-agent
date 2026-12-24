import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tconv_cs_kernel(Xp, Wp, Bp, OUTp,
                     Cin: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                     oH: tl.constexpr, oW: tl.constexpr, oHW: tl.constexpr,
                     sh: tl.constexpr, sw: tl.constexpr,
                     ph: tl.constexpr, pw: tl.constexpr,
                     CS: tl.constexpr, SP: tl.constexpr, CH: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1)
    cvec = tl.arange(0, CS)
    dvec = tl.arange(0, SP)
    hvec = tl.arange(0, CH)
    r0 = (s - b) // SP
    r = r0 * SP + dvec
    rr = r * oW + (b - r0 * SP)
    valid_out = (r0 * SP < oH) & (r < oH) & (rr < oHW)

    q = b - r0 * SP - dvec * oW
    iwc = (q - 2 + pw) // sw
    iwc = tl.maximum(iwc, 0)
    iwc = tl.minimum(iwc, W - 1)
    ihc = (r - 2 + ph) // sh
    ihc = tl.maximum(ihc, 0)
    ihc = tl.minimum(ihc, H - 1)
    wcol = tl.load(Wp + dvec * (Cin * 9) + cvec[:, None] * (H * W) + iwc[None, :] * W + ihc[:, None],
                   mask=valid_out[None, :], other=0.0)
    bv = tl.load(Bp + cvec)
    bv = bv + tl.where(cvec == 0, 1.0, 0.0)
    wcol = tl.where(cvec[None, :] == 0, wcol * bv[:, None], wcol)
    bias_row = tl.sum(tl.where(cvec[None, :] == 0, wcol * bv[:, None], 0.0), 1)

    acc = tl.zeros((SP, CS), dtype=tl.float32)
    acc += bias_row[:, None]
    base_x = Xp + b * (Cin * H * W)
    for hh in tl.static_range(0, H, CH):
        h = hh + hvec
        for kx in tl.static_range(3):
            for ky in tl.static_range(3):
                ih = ihc - ky
                iw = iwc - kx
                m1 = valid_out[:, None] & (h[None, :] >= 0) & (h[None, :] < H) & (iw[:, None] >= 0) & (iw[:, None] < W)
                g = tl.zeros((SP, CS), dtype=tl.float32)
                for i in tl.static_range(Cin):
                    xval = tl.load(base_x + i * (H * W) + h[:, None] * W + iw[None, :],
                                   mask=m1, other=0.0)
                    wrow = tl.load(Wp + i * (9 * CS) + cvec * (H * W) + kx * (3 * CS) + ky)
                    g += tl.dot(xval, tl.reshape(wrow, (1, CS)))
                acc += tl.dot(g, wcol)
    tl.store(OUTp + (b * CS + cvec[None, :]) * oHW + rr[:, None], acc,
             mask=valid_out[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding)

    def forward(self, x):
        B, Cin, H, W = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        sh = sw = self.stride
        ph = pw = self.padding
        opx = opy = self.output_padding
        oH = (H - 1) * sh + 2 * ph - K + 1 + opy
        oW = (W - 1) * sw + 2 * pw - K + 1 + opx
        w = self.conv_transpose.weight  # (Cout, Cin, K, K)
        out = torch.empty((B, Cout, oH, oW), dtype=x.dtype, device=x.device)
        out_chw = out.permute(0, 2, 3, 1)
        SP = 32
        CS = 32
        CH = 8
        n_s = (oH * oW + SP - 1) // SP
        grid = (B, n_s)
        _tconv_cs_kernel[grid](x, w, self.bias, out_chw,
                               Cin, H, W, oH, oW, oH * oW,
                               sh, sw, ph, pw,
                               CS, SP, CH)
        return out
