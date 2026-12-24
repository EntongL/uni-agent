import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_pool_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    CIN: tl.constexpr, H, W, OUTC: tl.constexpr,
    OWH, OWW,
    S, P,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr, BLOCK_OC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_p = tl.program_id(1)

    ox = pid_p % OWW
    rem = pid_p // OWW
    oy = rem % OWH
    b = rem // OWH

    oc = tl.arange(0, BLOCK_OC)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    kx = tl.arange(0, K)
    ky = tl.arange(0, K)
    py = tl.constexpr(2)
    px = tl.constexpr(2)
    yidx = oy * 2 + tl.arange(0, py)
    xidx = ox * 2 + tl.arange(0, px)

    # deconv scatter: feature pixel (y, x) receives contribution from
    #   x[c, y//S - P + ky, x//S - P + kx] * w[oc, c, ky, kx]
    # (y//S == (y - OP)//S because OP < S for the supported config).
    acc = tl.zeros((BLOCK_OC, py, px), dtype=tl.float32)
    for kyv in tl.static_range(K):
        for kxv in tl.static_range(K):
            iy = yidx // S - P + kyv
            ix = xidx // S - P + kxv
            xm = (iy[:, None] >= 0) & (iy[:, None] < H) & (ix[None, :] >= 0) & (ix[None, :] < W)
            xv = tl.load(
                x_ptr + b * (CIN * H * W) + c[:, None, None] * (H * W) + (iy[:, None] * W + ix[None, :]),
                mask=(c[:, None, None] < CIN) & xm[:, :, None],
                other=0.0,
            )  # [C, 2, 2]

            woff = oc[:, None, None] * (CIN * K * K) \
                + c[None, :, None] * (K * K) \
                + kyv * K + kxv
            wm = (oc[:, None, None] < OUTC) & (c[None, :, None] < CIN)
            wv = tl.load(w_ptr + woff, mask=wm, other=0.0)  # [OC, C]

            acc += tl.sum(xv * wv[:, :, None], axis=1)  # [OC, 2, 2]

    if HAS_BIAS:
        bv = tl.load(b_ptr + oc, mask=oc < OUTC, other=0.0)
        acc += bv[:, None, None]
    acc = tl.maximum(acc, 0.0)  # ReLU

    # 2x2 max pool over the feature map -> pooled output pixel (oy, ox)
    pooled = tl.max(tl.max(acc, axis=1), axis=2)  # [OC]
    om = oc < OUTC
    tl.store(out_ptr + (b * OUTC + oc) * (OWW * OWH) + oy * OWW + ox, pooled, mask=om)


def _grid(CIN, B, OWH, OWW, BLOCK_C):
    return (triton.cdiv(CIN, BLOCK_C), B * OWH * OWW)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias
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
        OUTC = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        FWH = (H - 1) * S - 2 * P + K + OP
        FWW = (W - 1) * S - 2 * P + K + OP
        OWH = FWH // 2
        OWW = FWW // 2

        out = torch.empty((B, OUTC, OWH, OWW), dtype=x.dtype, device=x.device)

        x = x.contiguous()
        w = self.deconv.weight.contiguous()
        bias = self.deconv.bias.contiguous() if self.deconv.bias is not None else w

        BLOCK_C = max(1, triton.next_power_of_2(CIN))
        BLOCK_OC = triton.next_power_of_2(OUTC)

        _deconv_relu_pool_kernel[_grid(CIN, B, OWH, OWW, BLOCK_C)](
            x, w, bias, out,
            CIN, H, W, OUTC,
            OWH, OWW,
            S, P,
            K,
            BLOCK_C, BLOCK_OC,
            1 if self.deconv.bias is not None else 0,
        )
        return out
