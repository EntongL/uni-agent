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
    # Tile sizes are literal power-of-2 constants (required for tl.arange).
    # Supported config: CIN=3 (->4), OUTC=16, K=3 (->4).
    BLC = 4   # in-channel tile (covers CIN=3)
    BOC = 16  # out-channel tile (covers OUTC=16)
    BK = 4    # kernel tile (covers K=3)

    pid_c = tl.program_id(0)
    pid_p = tl.program_id(1)

    ox = pid_p % OWW
    rem = pid_p // OWW
    oy = rem % OWH
    b = rem // OWH

    oc = tl.arange(0, BOC)
    c = pid_c * BLC + tl.arange(0, BLC)
    kx = tl.arange(0, BK)
    ky = tl.arange(0, BK)
    yidx = oy * 2 + tl.arange(0, 2)
    xidx = ox * 2 + tl.arange(0, 2)

    # deconv scatter: feature pixel (y, x) receives contribution from
    #   x[c, y//S - P + ky, x//S - P + kx] * w[oc, c, ky, kx]
    # (y//S == (y - OP)//S because OP < S for the supported config).
    acc = tl.zeros((BOC, 2, 2), dtype=tl.float32)
    for kyv in tl.static_range(3):
        for kxv in tl.static_range(3):
            iy = yidx // S - P + kyv
            ix = xidx // S - P + kxv
            xm = (iy[:, None] >= 0) & (iy[:, None] < H) & (ix[None, :] >= 0) & (ix[None, :] < W)
            xv = tl.load(
                x_ptr + b * (CIN * H * W) + c[:, None, None] * (H * W) + (iy[:, None] * W + ix[None, :]),
                mask=(c[:, None, None] < CIN) & xm[:, :, None],
                other=0.0,
            )  # [4, 2, 2]

            woff = oc[:, None, None] * (CIN * 9) \
                + c[None, :, None] * 9 \
                + kyv * 3 + kxv
            wm = (oc[:, None, None] < OUTC) & (c[None, :, None] < CIN)
            wv = tl.load(w_ptr + woff, mask=wm, other=0.0)  # [16, 4]

            acc += tl.sum(xv * wv[:, :, None], axis=1)  # [16, 2, 2]

    bv = tl.load(b_ptr + oc, mask=oc < OUTC, other=0.0)
    acc += bv[:, None, None]
    acc = tl.maximum(acc, 0.0)  # ReLU

    # 2x2 max pool over the feature map -> pooled output pixel (oy, ox)
    pooled = tl.max(tl.max(acc, axis=1), axis=2)  # [16]
    om = oc < OUTC
    tl.store(out_ptr + (b * OUTC + oc) * (OWW * OWH) + oy * OWW + ox, pooled, mask=om)


def _grid(CIN, B, OWH, OWW):
    return (triton.cdiv(CIN, 4), B * OWH * OWW)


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

        _deconv_relu_pool_kernel[_grid(CIN, B, OWH, OWW)](
            x, w, bias, out,
            CIN, H, W, OUTC,
            OWH, OWW,
            S, P,
        )
        return out
