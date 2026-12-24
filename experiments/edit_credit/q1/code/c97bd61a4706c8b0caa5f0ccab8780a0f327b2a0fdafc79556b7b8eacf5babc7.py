import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    X, W, OUT,
    in_channels, in_height, in_width,
    pad_height, pad_width,
    out_h, out_w,
    num_h_tiles, num_w_tiles,
    value,
    BH: tl.constexpr, BW: tl.constexpr,
):
    b = tl.program_id(0)
    ch = tl.program_id(1)
    pid_hw = tl.program_id(2)
    pid_h = pid_hw // num_w_tiles
    pid_w = pid_hw % num_w_tiles

    offs_h = pid_h * BH + tl.arange(0, BH)
    offs_w = pid_w * BW + tl.arange(0, BW)
    hmask = offs_h < out_h
    wmask = offs_w < out_w
    m2d = hmask[:, None] & wmask[None, :]

    # W index: ((b*in_channels + ch)*out_h + h)*out_w + w
    w_off = ((b * in_channels + ch) * out_h + offs_h[:, None]) * out_w + offs_w[None, :]
    w = tl.load(W + w_off, mask=m2d, other=0.0)

    # padded value: x[b, ch, h-ph, w-pw] where interior else value
    in_r = offs_h[:, None] - pad_height
    in_c = offs_w[None, :] - pad_width
    interior = (in_r >= 0) & (in_r < in_height) & (in_c >= 0) & (in_c < in_width) & m2d
    x_off = ((b * in_channels + ch) * in_height + in_r) * in_width + in_c
    x = tl.load(X + x_off, mask=interior, other=0.0)
    xp = tl.where(interior, x, value)

    out = xp + w * xp
    out_off = ((b * in_channels + ch) * out_h + offs_h[:, None]) * out_w + offs_w[None, :]
    tl.store(OUT + out_off, out, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.batch_size = input_shape[0]
        self.in_channels = input_shape[1]
        self.height = input_shape[2]
        self.width = input_shape[3]
        self.out_height = input_shape[2] + 2 * pad_height
        self.out_width = input_shape[3] + 2 * pad_width

    def forward(self, x):
        batch = self.batch_size
        ch = self.in_channels
        H = self.height
        W = self.width
        ph = self.pad_height
        pw = self.pad_width
        OH = self.out_height
        OW = self.out_width

        out = torch.empty((batch, ch, OH, OW), device=x.device, dtype=x.dtype)
        BH = 32
        BW = 32
        num_h_tiles = triton.cdiv(OH, BH)
        num_w_tiles = triton.cdiv(OW, BW)
        grid = (batch, ch, num_h_tiles * num_w_tiles)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            ch, H, W,
            ph, pw,
            OH, OW,
            num_h_tiles, num_w_tiles,
            self.value,
            BH=BH, BW=BW,
        )
        return out
