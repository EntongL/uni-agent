import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_kernel(
    src_ptr, dst_ptr,
    B, C, H, W, Hs, Ws,
    scale,
    TILE: tl.constexpr,
):
    # Fixed grid of 256 programs. Each program loops over consecutive output
    # rows of the flattened (B, C, Hs) space and processes the full Ws width
    # in TILE-wide chunks.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    total_rows = B * C * Hs
    for r0 in range(pid, total_rows, npg):
        b = r0 // (C * Hs)
        rem = r0 % (C * Hs)
        c = rem // Hs
        out_h = rem % Hs

        # nn.Upsample bilinear, align_corners=False coordinate mapping.
        src_h = (out_h + 0.5) * scale - 0.5
        h0 = src_h.to(tl.int32)
        h1 = h0 + 1
        th = src_h - h0.to(tl.float32)
        mh0 = (h0 >= 0) & (h0 < H)
        mh1 = (h1 >= 0) & (h1 < H)

        src_base = (b * C + c) * H * W
        dst_base = (b * C + c) * Hs * Ws
        row_dst = dst_base + out_h * Ws

        for wt in range(0, Ws, TILE):
            offs = wt + tl.arange(0, TILE)
            out_w = offs
            wmask = out_w < Ws

            src_w = (out_w + 0.5) * scale - 0.5
            w0 = src_w.to(tl.int32)
            w1 = w0 + 1
            tw = src_w - w0.to(tl.float32)
            mw0 = (w0 >= 0) & (w0 < W) & wmask
            mw1 = (w1 >= 0) & (w1 < W) & wmask

            w00 = (1.0 - th) * (1.0 - tw)
            w01 = (1.0 - th) * tw
            w10 = th * (1.0 - tw)
            w11 = th * tw

            v00 = tl.load(src_ptr + src_base + h0 * W + w0, mask=mh0 & mw0, other=0.0)
            v01 = tl.load(src_ptr + src_base + h0 * W + w1, mask=mh0 & mw1, other=0.0)
            v10 = tl.load(src_ptr + src_base + h1 * W + w0, mask=mh1 & mw0, other=0.0)
            v11 = tl.load(src_ptr + src_base + h1 * W + w1, mask=mh1 & mw1, other=0.0)

            val = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11

            tl.store(dst_ptr + row_dst + out_w, val, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, scale_factor, mode):
        super().__init__()
        # Replicate nn.ConvTranspose2d parameter allocation + initialization so
        # the RNG stream matches the reference's transpose_conv.
        self.weight = nn.Parameter(
            torch.empty(in_channels, out_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.empty(out_channels))
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in)
        init.uniform_(self.bias, -bound, bound)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = F.conv_transpose2d(
            x, self.weight, self.bias,
            stride=self.stride, padding=self.padding,
            output_padding=self.output_padding,
        )
        if self.mode != "bilinear":
            return F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)
        B, C, H, W = x.shape
        s = self.scale_factor
        Hs = int(H * s)
        Ws = int(W * s)
        out = torch.empty((B, C, Hs, Ws), dtype=x.dtype, device=x.device)
        TILE = 64
        _upsample_bilinear_kernel[(256,)](
            x, out, B, C, H, W, Hs, Ws, s, TILE=TILE,
        )
        return out
