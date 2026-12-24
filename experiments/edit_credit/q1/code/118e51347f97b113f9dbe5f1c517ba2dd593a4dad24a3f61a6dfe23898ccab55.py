import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C_in, C_out, H, W,
    KH, KW, stride, padding, output_padding,
    OC_PER_PROG,
):
    # Direct (scatter) form of ConvTranspose2d.
    # out[n, co, oh, ow] = sum_{ci, kh, kw} x[n, ci, (oh-padding)/s, (ow-padding)/s] * w[co, ci, kh, kw]
    pid = tl.program_id(0)
    n = pid // C_out
    co = pid % C_out

    oh = tl.arange(0, 32)
    ow = tl.arange(0, 32)
    oH, oW = H, W

    acc = tl.zeros((32, 32), dtype=tl.float32)
    for ci in range(0, C_in):
        for kh in range(0, KH):
            for kw in range(0, KW):
                w_val = tl.load(w_ptr + co * C_in * KH * KW + ci * KH * KW + kh * KW + kw)
                # input coordinates
                ih = (oh - kh + padding) // stride
                iw = (ow - kw + padding) // stride
                valid = (oh >= kh - padding) & (ow >= kw - padding) & (ih >= 0) & (iw >= 0) & (ih < H) & (iw < W)
                x_val = tl.load(x_ptr + n * C_in * H * W + ci * H * W + ih * W + iw, mask=valid, other=0.0)
                acc += w_val * x_val

    b_val = tl.load(b_ptr + co)
    acc = acc + b_val
    # store
    off = (n * C_out + co) * oH * oW + oh[:, None] * oW + ow[None, :]
    tl.store(out_ptr + off, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _bilinear_kernel(
    x_ptr, out_ptr,
    C, H, W, oH, oW, scale,
    BLOCK: tl.constexpr,
):
    # Bilinear upsample with align_corners=False (torch default).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    N = x_ptr.shape[0] if False else tl.num_programs(1)  # placeholder, unused
    total = tl.num_programs(0) * tl.num_programs(1)
    for idx in range(pid, C * oH * oW, total):
        # decompose idx into (c, oh, ow)
        c = idx // (oH * oW)
        r = idx % (oH * oW)
        oh = r // oW
        ow = r % oW
        # source coords
        sy = (oh + 0.5) * scale - 0.5
        sx = (ow + 0.5) * scale - 0.5
        y0 = tl.floor(sy).to(tl.int32)
        x0 = tl.floor(sx).to(tl.int32)
        y1 = y0 + 1
        x1 = x0 + 1
        wy = sy - y0
        wx = sx - x0
        y0 = tl.maximum(tl.minimum(y0, H - 1), 0)
        y1 = tl.maximum(tl.minimum(y1, H - 1), 0)
        x0 = tl.maximum(tl.minimum(x0, W - 1), 0)
        x1 = tl.maximum(tl.minimum(x1, W - 1), 0)
        base = c * H * W
        v00 = tl.load(x_ptr + base + y0 * W + x0)
        v01 = tl.load(x_ptr + base + y0 * W + x1)
        v10 = tl.load(x_ptr + base + y1 * W + x0)
        v11 = tl.load(x_ptr + base + y1 * W + x1)
        top = v00 * (1.0 - wx) + v01 * wx
        bot = v10 * (1.0 - wx) + v11 * wx
        val = top * (1.0 - wy) + bot * wy
        tl.store(out_ptr + idx, val.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, scale_factor, mode):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.output_padding = output_padding if isinstance(output_padding, tuple) else (output_padding, output_padding)
        self.scale_factor = scale_factor
        self.mode = mode
        self.transpose_conv = nn.ConvTranspose2d(
            in_channels, out_channels, self.kernel_size, stride=self.stride,
            padding=self.padding, output_padding=self.output_padding
        )

    def forward(self, x):
        if self.mode != "bilinear":
            # fallback for non-bilinear modes
            return nn.Upsample(scale_factor=self.scale_factor, mode=self.mode)(self.transpose_conv(x))

        dev = x.device
        x = x.contiguous()
        B, C_in, H, W = x.shape
        C_out = self.out_channels
        KH, KW = self.kernel_size
        sH, sW = self.stride
        pH, pW = self.padding
        oH = (H - 1) * sH - 2 * pH + KH + self.output_padding[0]
        oW = (W - 1) * sW - 2 * pW + KW + self.output_padding[1]

        weight = self.transpose_conv.weight.detach().contiguous()
        bias = self.transpose_conv.bias.detach().contiguous()

        conv_out = torch.empty((B, C_out, oH, oW), dtype=x.dtype, device=dev)
        grid = (B * C_out,)
        _convT_kernel[grid](
            x, weight, bias, conv_out,
            C_in, C_out, H, W,
            KH, KW, sH, sW, pH, pW,
            1,
        )

        scale = self.scale_factor
        uH = int(round(oH * scale))
        uW = int(round(oW * scale))
        up = torch.empty((B, C_out, uH, uW), dtype=x.dtype, device=dev)
        total = C_out * uH * uW
        grid2 = (256,)
        _bilinear_kernel[grid2](conv_out, up, C_out, oH, oW, uH, uW, scale, BLOCK=256)
        return up
