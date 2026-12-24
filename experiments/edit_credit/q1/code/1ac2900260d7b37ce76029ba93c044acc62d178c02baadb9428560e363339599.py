import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_conv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C_in, C_out, H, W, H_out, W_out,
    SH, SW, PH, PW,
    N_TOTAL,
    KH: tl.constexpr, KW: tl.constexpr,
    C_IN: tl.constexpr,
):
    # Transposed convolution via the "scatter" formulation:
    #   out[n, co, h, w] = sum_{ci, kh, kw} x[n, ci, ih, iw] * w[ci, co, kh, kw]
    #   where ih = h // SH, iw = w // SW, kh = h - ih*SH, kw = w - iw*SW
    # and w is the nn.ConvTranspose2d weight of shape (C_in, C_out, KH, KW).
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)

    HW = H_out * W_out
    for pid in range(pid0, N_TOTAL, nprog):
        # decompose pid -> (n, co, h, w)
        co = pid // HW
        r = pid % HW
        h = r // W_out
        w = r % W_out
        n = co // C_out
        co = co % C_out

        ih = h // SH
        iw = w // SW
        kh = h - ih * SH
        kw = w - iw * SW
        valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

        acc = tl.load(b_ptr + co).to(tl.float32)
        if valid:
            in_offs = n * C_in * H * W + ih * W + iw
            for ci in tl.static_range(C_IN):
                xv = tl.load(x_ptr + in_offs + ci * H * W).to(tl.float32)
                wv = tl.load(w_ptr + ci * C_out * KH * KW + co * KH * KW + kh * KW + kw).to(tl.float32)
                acc += xv * wv

        out_offs = n * C_out * H_out * W_out + co * H_out * W_out + h * W_out + w
        tl.store(out_ptr + out_offs, acc)


@triton.jit
def _bilinear_upsample_kernel(
    x_ptr, out_ptr,
    C, H, W, H_out, W_out,
    SCALE,
    N_TOTAL,
):
    # Bilinear upsampling, align_corners=False (matches nn.Upsample).
    #   src_x = (w + 0.5) / SCALE - 0.5
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)

    HW = H_out * W_out
    for pid in range(pid0, N_TOTAL, nprog):
        c = pid // HW
        r = pid % HW
        h = r // W_out
        w = r % W_out
        n = c // C
        c = c % C

        sx = (w + 0.5) / SCALE - 0.5
        x0 = tl.floor(sx).to(tl.int32)
        fx = sx - tl.floor(sx)
        x1 = tl.minimum(x0 + 1, W - 1)
        x0 = tl.maximum(x0, 0)

        sy = (h + 0.5) / SCALE - 0.5
        y0 = tl.floor(sy).to(tl.int32)
        fy = sy - tl.floor(sy)
        y1 = tl.minimum(y0 + 1, H - 1)
        y0 = tl.maximum(y0, 0)

        base = n * C * H * W + c * H * W
        tl00 = tl.load(x_ptr + base + y0 * W + x0).to(tl.float32)
        tl01 = tl.load(x_ptr + base + y0 * W + x1).to(tl.float32)
        tl10 = tl.load(x_ptr + base + y1 * W + x0).to(tl.float32)
        tl11 = tl.load(x_ptr + base + y1 * W + x1).to(tl.float32)

        top = tl00 * (1.0 - fx) + tl01 * fx
        bot = tl10 * (1.0 - fx) + tl11 * fx
        val = top * (1.0 - fy) + bot * fy

        out_offs = n * C * H_out * W_out + c * H_out * W_out + h * W_out + w
        tl.store(out_ptr + out_offs, val)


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
        # our Triton conv matches the reference's conv (same layout (C_in, C_out, K, K)).
        ref = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        self.register_buffer("weight", ref.weight.data.clone())
        self.register_buffer("bias", ref.bias.data.clone())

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

        n_total = N * C_out * H_out * W_out
        grid = (256,)
        _transpose_conv_kernel[grid](
            x, self.weight, self.bias, conv,
            C_in, C_out, H, W, H_out, W_out,
            SH, SW, PH, PW,
            n_total,
            KH=KH, KW=KW, C_IN=C_in,
        )

        # Bilinear upsample (align_corners=False)
        H_up = int(round(H_out * self.scale_factor))
        W_up = int(round(W_out * self.scale_factor))
        out = torch.empty((N, C_out, H_up, W_up), dtype=x.dtype, device=x.device)

        n_total2 = N * C_out * H_up * W_up
        grid2 = (256,)
        _bilinear_upsample_kernel[grid2](
            conv, out,
            C_out, H_out, W_out, H_up, W_up,
            float(self.scale_factor),
            n_total2,
        )
        return out
