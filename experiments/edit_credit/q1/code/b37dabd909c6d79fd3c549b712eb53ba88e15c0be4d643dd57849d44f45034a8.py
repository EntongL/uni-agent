import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_upsample_kernel(
    x_ptr, out_ptr,
    C, H, W, H_out, W_out,
    SCALE,
):
    pid = tl.program_id(0)

    HW = H_out * W_out
    c = pid // HW
    r = pid % HW
    h = r // W_out
    w = r % W_out
    n = c // C
    c = c % C

    sx = w.to(tl.float32) / SCALE
    x0 = tl.floor(sx).to(tl.int32)
    fx = sx - tl.floor(sx)
    x1 = tl.minimum(x0 + 1, W - 1)

    y = h.to(tl.float32) / SCALE
    y0 = tl.floor(y).to(tl.int32)
    fy = y - tl.floor(y)
    y1 = tl.minimum(y0 + 1, H - 1)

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

        conv = F.conv_transpose2d(x, self.weight, self.bias,
                                  stride=self.stride, padding=self.padding,
                                  output_padding=self.output_padding)

        H_out, W_out = conv.shape[2], conv.shape[3]
        H_up = int(round(H_out * self.scale_factor))
        W_up = int(round(W_out * self.scale_factor))
        out = torch.empty((N, C_out, H_up, W_up), dtype=x.dtype, device=x.device)

        n_total2 = N * C_out * H_up * W_up
        grid2 = (n_total2,)
        _bilinear_upsample_kernel[grid2](
            conv, out,
            C_out, H_out, W_out, H_up, W_up,
            float(self.scale_factor),
        )
        return out
