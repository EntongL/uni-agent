import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_pool_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    CIN, H, W, OUTC,
    OWH, OWW,
    S, P,
):
    # Every tl.arange length must be a bare power-of-2 literal (no alias, no
    # tl.constexpr wrap, no runtime value) on this Triton fork.
    # Supported config: CIN=3 (->4), OUTC=16, K=3 (->4).
    pid = tl.program_id(0)

    ox = pid % OWW
    rem = pid // OWW
    oy = rem % OWH
    b = rem // OWH

    oc = tl.arange(0, 16)
    c = tl.arange(0, 4)
    x4 = ox * 2 + tl.arange(0, 4)   # 2x2 window x-pixels, reshaped to 2D
    y4 = oy * 2 + tl.arange(0, 4)   # 2x2 window y-pixels, reshaped to 2D

    # deconv scatter + ReLU + 2x2 max pool, fused. For each (ky, kx) tap:
    #   F[oc, y, x] = sum_c x[c, y//S - P + ky, x//S - P + kx] * w[oc, c, ky, kx]
    # (y//S == (y - OP)//S because OP < S for the supported config).
    # max-pool over the 2x2 window, then ReLU, accumulated over the 9 taps.
    mx = tl.zeros((16,), dtype=tl.float32)
    for kyv in tl.static_range(3):
        for kxv in tl.static_range(3):
            ix = x4 // S - P + kxv   # [4]
            iy = y4 // S - P + kyv   # [4]

            # x[c, iy, x] over the window -> [4, 4]
            xmask = (c[:, None] < CIN) & (iy[None, :] >= 0) & (iy[None, :] < H) \
                & (ix[None, :] >= 0) & (ix[None, :] < W)
            xv = tl.load(x_ptr + b * (CIN * H * W) + c[:, None] * (H * W) + (iy[None, :] * W + ix[None, :]), mask=xmask, other=0.0)

            # w[oc, c] at (kyv, kxv) -> [16, 4]
            woff = oc[:, None] * (CIN * 9) + c[None, :] * 9 + kyv * 3 + kxv
            wm = (oc[:, None] < OUTC) & (c[None, :] < CIN)
            wv = tl.load(w_ptr + woff, mask=wm, other=0.0)

            # part[oc, x] = sum_c w[oc,c] * x[c, x]
            part = tl.sum(wv[:, :, None] * xv[None, :, :], axis=1)  # [16, 4]
            part = tl.maximum(part, 0.0)  # ReLU before pool

            # max over the 2x2 window (xv rows are the 4 window pixels)
            wmax = tl.max(tl.reshape(part, (16, 2, 2)), axis=1)  # [16, 2]
            wmax = tl.max(wmax, axis=1)                          # [16]
            mx = tl.maximum(mx, wmax)

    bv = tl.load(b_ptr + oc, mask=oc < OUTC, other=0.0)
    mx += bv
    om = oc < OUTC
    tl.store(out_ptr + (b * OUTC + oc) * (OWW * OWH) + oy * OWW + ox, mx, mask=om)


def _grid(B, OWH, OWW):
    return (B * OWH * OWW,)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        B, CIN, H, W = x.shape
        OUTC = self.deconv.out_channels
        K = self.deconv.kernel_size[0]
        S = self.deconv.stride[0]
        P = self.deconv.padding[0]
        OP = self.deconv.output_padding[0]
        FWH = (H - 1) * S - 2 * P + K + OP
        FWW = (W - 1) * S - 2 * P + K + OP
        OWH = FWH // 2
        OWW = FWW // 2

        out = torch.empty((B, OUTC, OWH, OWW), dtype=x.dtype, device=x.device)

        x = x.contiguous()
        w = self.deconv.weight.contiguous()
        bias = self.deconv.bias if self.deconv.bias is not None else w

        _deconv_relu_pool_kernel[_grid(B, OWH, OWW)](
            x, w, bias, out,
            CIN, H, W, OUTC,
            OWH, OWW,
            S, P,
        )
        return out
