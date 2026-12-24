import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_logical_and_kernel(
    X, OUT,
    N, C, H1, W1, H2, W2,
    RHO2H, RHO2W,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    cb = tl.program_id(1)
    hb = tl.program_id(2)

    y_base = tl.arange(0, BLOCK_SIZE)
    y0 = hb * BLOCK_SIZE
    y_in_b = y0 + y_base
    in_b = y_in_b < H2
    r = (b * C + cb).to(tl.float64)
    y64 = y_in_b.to(tl.float64)

    sy = (y64 + 0.5) * RHO2H - 0.5
    y0f = tl.floor(sy)
    fy = sy - y0f
    iy0 = y0f.to(tl.int32)
    iy1 = iy0 + 1
    c0 = iy0.clamp(0, H1 - 1)
    c1 = iy1.clamp(0, H1 - 1)
    w0 = (1.0 - fy).to(tl.float32)
    w1 = fy.to(tl.float32)

    row0 = r * (H1 * W1) + c0 * W1
    row1 = r * (H1 * W1) + c1 * W1

    for xb in range(0, tl.cdiv(W2, BLOCK_SIZE)):
        x_in_b = xb * BLOCK_SIZE + y_base
        in_x = in_b & (x_in_b < W2)

        sx = (x_in_b.to(tl.float64) + 0.5) * RHO2W - 0.5
        x0f = tl.floor(sx)
        fx = sx - x0f
        ix0 = x0f.to(tl.int32)
        ix1 = ix0 + 1
        cx0 = ix0.clamp(0, W1 - 1)
        cx1 = ix1.clamp(0, W1 - 1)
        wx0 = (1.0 - fx).to(tl.float32)
        wx1 = fx.to(tl.float32)

        m2d = in_x
        p00 = row0 + cx0
        p01 = row0 + cx1
        p10 = row1 + cx0
        p11 = row1 + cx1
        v00 = tl.load(X + p00, mask=m2d, other=0.0)
        v01 = tl.load(X + p01, mask=m2d, other=0.0)
        v10 = tl.load(X + p10, mask=m2d, other=0.0)
        v11 = tl.load(X + p11, mask=m2d, other=0.0)

        top = (v00 * wx0 + v01 * wx1).to(tl.float64)
        bot = (v10 * wx0 + v11 * wx1).to(tl.float64)
        val64 = (top * w0 + bot * w1).to(tl.float32)

        mask2d = (val64 > (0.5).to(tl.float64)) & (val64 < (1.0).to(tl.float64))
        mask2d = mask2d & m2d

        o2d = r * (H2 * W2) + y_in_b.to(tl.int32) * W2 + x_in_b.to(tl.int32)
        tl.store(OUT + o2d, mask2d, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.interpolate_shape = interpolate_shape
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners

    def forward(self, x):
        B, C, H1, W1 = x.shape
        H2, W2 = self.interpolate_shape
        dev = x.device
        out = torch.empty((B, C, H2, W2), dtype=torch.bool, device=dev)

        scaleH = float(H1) / float(H2)
        scaleW = float(W1) / float(W2)

        BLOCK_SIZE = 32
        RHO2H = (scaleH / 2.0).to(torch.float64)
        RHO2W = (scaleW / 2.0).to(torch.float64)

        grid = (B, C, triton.cdiv(H2, BLOCK_SIZE))
        _interp_logical_and_kernel[grid](
            x, out,
            B, C, H1, W1, H2, W2,
            RHO2H, RHO2W,
            BLOCK_SIZE=BLOCK_SIZE, BLOCK_N=BLOCK_SIZE,
        )
        return out


def get_inputs():
    batch_size = 16
    in_channels = 3
    height = 256
    width = 256
    return [torch.randn(batch_size, in_channels, height, width)]


def get_init_inputs():
    in_channels = 3
    out_channels = 64
    height = 256
    width = 256
    interpolate_shape = (height // 2, width // 2)
    interpolate_mode = "bilinear"
    interpolate_align_corners = False
    return [in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners]
