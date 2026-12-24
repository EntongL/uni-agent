import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _transpose_conv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, C_out, H, W, H_out, W_out,
    KH, KW, SH, SW, PH, PW,
    C_OUT_BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    Ht = H_out * W_out
    h = pid_hw // W_out
    w = pid_hw % W_out

    c_offs = pid_c * C_OUT_BLOCK + tl.arange(0, C_OUT_BLOCK)
    c_mask = c_offs < C_out

    acc = tl.zeros((C_OUT_BLOCK,), dtype=tl.float32)
    acc += tl.load(b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            ih = (h * SH) + kh - PH
            iw = (w * SW) + kw - PW
            if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W):
                in_offs = pid_n * C_in * H * W + ih * W + iw
                for ci in tl.static_range(C_in):
                    xv = tl.load(x_ptr + in_offs + ci * H * W).to(tl.float32)
                    wptr = (c_offs * C_in * KH * KW) + (ci * KH * KW) + (kh * KW) + kw
                    wv = tl.load(w_ptr + wptr, mask=c_mask, other=0.0).to(tl.float32)
                    acc += xv * wv

    out_offs = pid_n * C_out * H_out * W_out + c_offs * H_out * W_out + h * W_out + w
    tl.store(out_ptr + out_offs, acc, mask=c_mask)


@triton.jit
def _bilinear_upsample_kernel(
    x_ptr, out_ptr,
    N, C, H, W, H_out, W_out,
    SCALE,
    W_BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    w_offs = tl.arange(0, W_BLOCK)
    w_mask = w_offs < W_out

    sx = w_offs.to(tl.float32) / SCALE
    x0 = tl.floor(sx).to(tl.int32)
    fx = sx - tl.floor(sx)
    x1 = tl.minimum(x0 + 1, W - 1)

    y = pid_h.to(tl.float32) / SCALE
    y0 = tl.floor(y).to(tl.int32)
    fy = y - tl.floor(y)
    y1 = tl.minimum(y0 + 1, H - 1)

    base = pid_n * C * H * W + pid_c * H * W
    tl00 = tl.load(x_ptr + base + y0 * W + x0, mask=w_mask, other=0.0).to(tl.float32)
    tl01 = tl.load(x_ptr + base + y0 * W + x1, mask=w_mask, other=0.0).to(tl.float32)
    tl10 = tl.load(x_ptr + base + y1 * W + x0, mask=w_mask, other=0.0).to(tl.float32)
    tl11 = tl.load(x_ptr + base + y1 * W + x1, mask=w_mask, other=0.0).to(tl.float32)

    top = tl00 * (1.0 - fx) + tl01 * fx
    bot = tl10 * (1.0 - fx) + tl11 * fx
    val = top * (1.0 - fy) + bot * fy

    out_offs = pid_n * C * H_out * W_out + pid_c * H_out * W_out + pid_h * W_out + w_offs
    tl.store(out_ptr + out_offs, val, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, scale_factor, mode):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.scale_factor = scale_factor
        self.mode = mode

        # Initialize weights/biases identically to nn.ConvTranspose2d so that
        # our Triton conv matches the reference's reference conv.
        ref = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        w = ref.weight.data.clone()
        b = ref.bias.data.clone()
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def _conv_transpose_out_hw(self, H, W):
        return (H - 1) * self.stride - 2 * self.padding + self.kernel_size + self.output_padding, \
               (W - 1) * self.stride - 2 * self.padding + self.kernel_size + self.output_padding

    def forward(self, x):
        N, C_in, H, W = x.shape
        C_out = self.out_channels
        KH = KW = self.kernel_size
        SH = SW = self.stride
        PH = PW = self.padding

        H_out, W_out = self._conv_transpose_out_hw(H, W)
        conv = torch.empty((N, C_out, H_out, W_out), dtype=x.dtype, device=x.device)

        C_OUT_BLOCK = 16
        grid = (N, triton.cdiv(C_out, C_OUT_BLOCK), H_out * W_out)
        _transpose_conv_kernel[grid](
            x, self.weight, self.bias, conv,
            N, C_in, C_out, H, W, H_out, W_out,
            KH, KW, SH, SW, PH, PW,
            C_OUT_BLOCK=C_OUT_BLOCK,
        )

        # Bilinear upsample (align_corners=False)
        H_up = int(round(H_out * self.scale_factor))
        W_up = int(round(W_out * self.scale_factor))
        out = torch.empty((N, C_out, H_up, W_up), dtype=x.dtype, device=x.device)

        W_BLOCK = triton.next_power_of_2(W_up)
        grid2 = (N, C_out, H_up)
        _bilinear_upsample_kernel[grid2](
            conv, out,
            N, C_out, H_out, W_out, H_up, W_up,
            float(self.scale_factor),
            W_BLOCK=W_BLOCK,
        )
        return out
