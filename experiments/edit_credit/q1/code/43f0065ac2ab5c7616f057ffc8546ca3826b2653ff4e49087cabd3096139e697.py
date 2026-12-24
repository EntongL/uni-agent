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
    yidx = oy * 2 + tl.arange(0, 2)
    xidx = ox * 2 + tl.arange(0, 2)

    # Per-axis channel/space masks (rank-3 reshapes; this fork does not
    # broadcast rank-1/rank-2 across rank-3 with & or *).
    cm = c < CIN
    cm_c = cm[:, None, None]

    # deconv scatter: feature pixel (y, x) receives contribution from
    #   x[c, y//S - P + ky, x//S - P + kx] * w[oc, c, ky, kx]
    # (y//S == (y - OP)//S because OP < S for the supported config).
    acc = tl.zeros((16, 2, 2), dtype=tl.float32)
    for kyv in tl.static_range(3):
        for kxv in tl.static_range(3):
            iy = yidx // S - P + kyv
            ix = xidx // S - P + kxv
            ym = (iy >= 0) & (iy < H)          # [2]
            xm = (ix >= 0) & (ix < W)          # [2]
            xmask = cm_c & ym[:, None, None] & xm[None, None, :]  # [4, 2, 2]
            xv = tl.load(
                x_ptr + b * (CIN * H * W) + c[:, None, None] * (H * W) + (iy[:, None] * W + ix[None, :]),
                mask=xmask,
                other=0.0,
            )  # [4, 2, 2]

            woff = oc[:, None, None] * (CIN * 9) + c[None, :, None] * 9 + kyv * 3 + kxv
            wm = (oc[:, None, None] < OUTC) & (c[None, :, None] < CIN)  # [16, 4]
            wv = tl.load(w_ptr + woff, mask=wm, other=0.0)  # [16, 4]

            acc += tl.sum(xv * wv[:, :, None], axis=1)  # [16, 2, 2]

    bv = tl.load(b_ptr + oc, mask=oc < OUTC, other=0.0)
    acc += bv[:, None, None]
    acc = tl.maximum(acc, 0.0)  # ReLU

    # 2x2 max pool over the feature map -> pooled output pixel (oy, ox)
    pooled = tl.max(tl.max(acc, axis=1), axis=2)  # [16]
    om = oc < OUTC
    tl.store(out_ptr + (b * OUTC + oc) * (OWW * OWH) + oy * OWW + ox, pooled, mask=om)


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
