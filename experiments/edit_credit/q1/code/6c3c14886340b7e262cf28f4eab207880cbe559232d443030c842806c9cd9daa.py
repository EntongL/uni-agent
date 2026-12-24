import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_kernel(
    src_ptr, dst_ptr,
    H, W, Hs, Ws, C,
    scale,
    TILE: tl.constexpr,
):
    # Grid: (B * C * Hs, num_w_tiles). Each program handles a row of TILE
    # consecutive output columns for one (batch, channel, out_row).
    pid0 = tl.program_id(0)
    wt = tl.program_id(1)

    HWs = Hs * Ws
    r = pid0 % HWs
    bc = pid0 // HWs
    c = bc % C
    b = bc // C
    out_h = r // Ws
    out_w0 = r % Ws

    offs = wt * TILE + tl.arange(0, TILE)
    out_w = out_w0 + offs
    wmask = out_w < Ws

    # nn.Upsample bilinear, align_corners=False coordinate mapping.
    src_h = (out_h + 0.5) * scale - 0.5
    src_w = (out_w + 0.5) * scale - 0.5

    h0 = src_h.to(tl.int32)
    w0 = src_w.to(tl.int32)
    h1 = h0 + 1
    w1 = w0 + 1
    th = src_h - h0.to(tl.float32)
    tw = src_w - w0.to(tl.float32)

    mh0 = (h0 >= 0) & (h0 < H)
    mh1 = (h1 >= 0) & (h1 < H)
    mw0 = (w0 >= 0) & (w0 < W) & wmask
    mw1 = (w1 >= 0) & (w1 < W) & wmask

    w00 = (1.0 - th) * (1.0 - tw)
    w01 = (1.0 - th) * tw
    w10 = th * (1.0 - tw)
    w11 = th * tw

    # src layout: (B, C, H, W); dst layout: (B, C, Hs, Ws)
    src_base = (b * C + c) * H * W
    dst_base = (b * C + c) * Hs * Ws

    v00 = tl.load(src_ptr + src_base + h0 * W + w0, mask=mh0 & mw0, other=0.0)
    v01 = tl.load(src_ptr + src_base + h0 * W + w1, mask=mh0 & mw1, other=0.0)
    v10 = tl.load(src_ptr + src_base + h1 * W + w0, mask=mh1 & mw0, other=0.0)
    v11 = tl.load(src_ptr + src_base + h1 * W + w1, mask=mh1 & mw1, other=0.0)

    val = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11

    tl.store(dst_ptr + dst_base + out_h * Ws + out_w, val, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, scale_factor, mode):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.scale_factor = scale_factor
        self.mode = mode
        self.conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )

    def forward(self, x):
        x = self.conv(x)
        if self.mode != "bilinear":
            return F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)
        B, C, H, W = x.shape
        s = self.scale_factor
        Hs = int(H * s)
        Ws = int(W * s)
        out = torch.empty((B, C, Hs, Ws), dtype=x.dtype, device=x.device)
        TILE = 64
        num_w_tiles = triton.cdiv(Ws, TILE)
        grid = (B * C * Hs, num_w_tiles)
        _upsample_bilinear_kernel[grid](
            x, out, H, W, Hs, Ws, C, s, TILE=TILE,
        )
        return out
