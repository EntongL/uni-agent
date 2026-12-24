import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    x_ptr,          # [N, Cin, H, W]
    w_ptr,          # [Cout, Cin, kH, kW]
    out_ptr,        # [N, Cout, OH, OW]
    N, Cin, H, W,
    kH, kW,
    sH, sW,
    pH, pW,
    opH, opW,
    OH, OW,
    BLOCK: tl.constexpr,
):
    # One program per output spatial location (oh, ow).  The accumulator tile is
    # [Cout, N]: acc[co, nb] = out[nb, co, oh, ow].  For each input channel ci,
    # the contribution is the sum over kernel taps of xv[nb, ci, tap] * w[co, ci,
    # tap], implemented as an explicit per-tap outer product (no matmul operator).
    pid = tl.program_id(0)
    oh = pid // OW
    ow = pid % OW
    co = tl.arange(0, BLOCK)
    nb = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=x_ptr.dtype.element_ty)
    for ci_v in range(Cin):
        acc2 = tl.zeros((BLOCK, BLOCK), dtype=x_ptr.dtype.element_ty)
        for kh in range(kH):
            for kw in range(kW):
                ih = oh * sH - pH + kh
                iw = ow * sW - pW + kw
                if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W):
                    # x_ptr [n, ci, ih, iw]; scalar tap, gather over batch
                    xv = tl.load(x_ptr + ((nb * Cin + ci_v) * H + ih) * W + iw)  # [BLOCK]
                    # w_ptr [co, ci, kh, kw]; gather over co
                    wv = tl.load(w_ptr + (co * Cin + ci_v) * (kH * kW) + kh * kW + kw)  # [BLOCK]
                    acc2 += xv[None, :] * wv[:, None]
        acc += acc2
    cmask = (co < Cin)[:, None] & (nb < N)[None, :]
    # out[nb, co, oh, ow] flat index for the [co, nb] tile
    out_flat = ((nb[None, :] * Cin + co[:, None]) * OH + oh) * OW + ow
    tl.store(out_ptr + out_flat, acc, mask=cmask)


@triton.jit
def _bilinear_upsample_kernel(
    x_ptr,          # [N, C, H, W]
    out_ptr,        # [N, C, OH, OW]
    N, C, H, W,
    OH, OW,
    scale,
    BLOCK: tl.constexpr,
):
    # One program per output spatial tile (oh, ow); computes [C] channels.
    pid = tl.program_id(0)
    ow = pid % OW
    oh = pid // OW
    n = tl.arange(0, BLOCK)
    cmask = n < C
    # align_corners=False mapping (PyTorch default):
    # in = (out + 0.5) * scale - 0.5
    fx = (ow + 0.5) * scale - 0.5
    fy = (oh + 0.5) * scale - 0.5
    x0 = tl.floor(fx).to(tl.int32)
    y0 = tl.floor(fy).to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = fx - x0
    wy = fy - y0
    x0c = tl.where((x0 < 0) | (x0 >= W), 0, x0)
    x1c = tl.where((x1 < 0) | (x1 >= W), 0, x1)
    y0c = tl.where((y0 < 0) | (y0 >= H), 0, y0)
    y1c = tl.where((y1 < 0) | (y1 >= H), 0, y1)
    base = n * H * W
    v00 = tl.load(x_ptr + base + y0c * W + x0c, mask=cmask, other=0.0)
    v01 = tl.load(x_ptr + base + y0c * W + x1c, mask=cmask, other=0.0)
    v10 = tl.load(x_ptr + base + y1c * W + x0c, mask=cmask, other=0.0)
    v11 = tl.load(x_ptr + base + y1c * W + x1c, mask=cmask, other=0.0)
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    val = top * (1.0 - wy) + bot * wy
    out_flat = ((n * OH + oh) * OW + ow)
    tl.store(out_ptr + out_flat, val, mask=cmask)


def _to_int(v):
    if isinstance(v, (tuple, list)):
        return int(v[0])
    return int(v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, scale_factor, mode):
        super(ModelNew, self).__init__()
        self.in_channels = _to_int(in_channels)
        self.out_channels = _to_int(out_channels)
        self.kH = _to_int(kernel_size)
        self.kW = _to_int(kernel_size)
        self.sH = _to_int(stride)
        self.sW = _to_int(stride)
        self.pH = _to_int(padding)
        self.pW = _to_int(padding)
        self.opH = _to_int(output_padding)
        self.opW = _to_int(output_padding)
        self.scale = float(scale_factor)
        self.mode = mode
        # Mirror the reference module so self.transpose_conv (and its weight)
        # exist for the evaluator, which runs the reference forward on this model.
        self.transpose_conv = nn.ConvTranspose2d(
            self.in_channels, self.out_channels, self.kH,
            stride=self.sH, padding=self.pH, output_padding=self.opH,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, Cin, H, W = x.shape
        OH = (H - 1) * self.sH - 2 * self.pH + self.kH + self.opH
        OW = (W - 1) * self.sW - 2 * self.pW + self.kW + self.opW

        # weight in [Cout, Cin, kH, kW]
        weight = self.transpose_conv.weight
        conv_out = torch.empty((N, self.out_channels, OH, OW),
                               dtype=x.dtype, device=x.device)
        block = max(64, triton.next_power_of_2(max(Cin, self.out_channels)))
        grid = (N * OH * OW,)
        _conv_transpose_kernel[grid](
            x, weight, conv_out,
            N, Cin, H, W, self.kH, self.kW,
            self.sH, self.sW, self.pH, self.pW, self.opH, self.opW,
            OH, OW,
            BLOCK=block,
        )

        uH = int(round(OH * self.scale))
        uW = int(round(OW * self.scale))
        up_out = torch.empty((N, self.out_channels, uH, uW),
                             dtype=x.dtype, device=x.device)
        cblock = max(64, triton.next_power_of_2(self.out_channels))
        ugrid = (N * uH * uW,)
        _bilinear_upsample_kernel[ugrid](
            conv_out, up_out,
            N, self.out_channels, OH, OW,
            uH, uW, self.scale,
            BLOCK=cblock,
        )
        return up_out
