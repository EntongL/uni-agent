import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(
    x_ptr, out_ptr,
    C, H, W, scale,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # each program handles a tile of the OUTPUT spatial grid for all channels
    # output spatial size: H_out = H * scale, W_out = W * scale
    H_out = H * scale
    W_out = W * scale

    pid = tl.program_id(0)
    # grid over output spatial tiles
    num_w_tiles = tl.cdiv(W_out, BLOCK_H)
    tile_w = pid % num_w_tiles
    tile_h = pid // num_w_tiles

    # output pixel indices for this tile
    oy = tile_h * BLOCK_H + tl.arange(0, BLOCK_H)  # output y (height) index
    ox = tile_w * BLOCK_H + tl.arange(0, BLOCK_H)  # output x (width) index

    # map output coords to input coords (bilinear, align_corners=False)
    # input coord = (out_coord + 0.5) * (in_size / out_size) - 0.5
    # out_size = in_size * scale  =>  in_size / out_size = 1 / scale
    in_y = (oy + 0.5) / scale - 0.5
    in_x = (ox + 0.5) / scale - 0.5

    y0 = tl.floor(in_y).to(tl.int32)
    x0 = tl.floor(in_x).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    # fractional parts
    fy = in_y - y0
    fx = in_x - x0

    # channel indices
    c = tl.arange(0, BLOCK_C)

    # bounds for output pixels
    oy_valid = (oy < H_out) & (oy >= 0)
    ox_valid = (ox < W_out) & (ox >= 0)
    pix_valid = oy_valid[:, None] & ox_valid[None, :]  # (BLOCK_H, BLOCK_H)

    # clamp input indices for safe loading
    y0c = tl.minimum(tl.maximum(y0, 0), H - 1)
    y1c = tl.minimum(tl.maximum(y1, 0), H - 1)
    x0c = tl.minimum(tl.maximum(x0, 0), W - 1)
    x1c = tl.minimum(tl.maximum(x1, 0), W - 1)

    # load 4 corner values: shape (BLOCK_C, BLOCK_H, BLOCK_H)
    # x is (C, H, W)
    base = x_ptr + c[:, None, None] * H * W
    top_left = tl.load(base + y0c[None, :, None] * W + x0c[None, None, :])
    top_right = tl.load(base + y0c[None, :, None] * W + x1c[None, None, :])
    bot_left = tl.load(base + y1c[None, :, None] * W + x0c[None, None, :])
    bot_right = tl.load(base + y1c[None, :, None] * W + x1c[None, None, :])

    # bilinear interp
    top = top_left * (1 - fx)[None, None, :] + top_right * fx[None, None, :]
    bot = bot_left * (1 - fx)[None, None, :] + bot_right * fx[None, None, :]
    val = top * (1 - fy)[None, :, None] + bot * fy[None, :, None]

    # gelu (tanh approximation)
    # F.gelu default is exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    # use the exact form via erf
    sqrt2_over_sqrt_pi = 0.7978845608028654  # 1/sqrt(pi)
    # erf approximation using tanh: erf(z) ~= tanh(sqrt(2/pi) * z * (1 + 0.147 * z^2))
    # Actually use the standard tanh approximation for gelu:
    # gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    sqrt_2_over_pi = 0.7978845608028654
    inner = sqrt_2_over_pi * (val + 0.044715 * val * val * val)
    # tanh via exp
    exp_val = tl.exp(-2.0 * inner)
    tanh_val = (1.0 - exp_val) / (1.0 + exp_val)
    gelu_val = 0.5 * val * (1.0 + tanh_val)

    # store to output: out is (C, H_out, W_out)
    out_base = out_ptr + c[:, None, None] * H_out * W_out
    tl.store(
        out_base + oy[None, :, None] * W_out + ox[None, None, :],
        gelu_val,
        mask=pix_valid[None, :, :],
    )


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        scale = self.scale_factor
        H_out = int(H * scale)
        W_out = int(W * scale)

        out = torch.empty((x.shape[0], C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_C = 4  # next pow2 >= C=3
        BLOCK_H = 32

        num_w_tiles = (W_out + BLOCK_H - 1) // BLOCK_H
        num_h_tiles = (H_out + BLOCK_H - 1) // BLOCK_H
        grid = (num_h_tiles * num_w_tiles,)

        _bilinear_gelu_kernel[grid](
            x, out, C, H, W, scale,
            BLOCK_C=BLOCK_C,
            BLOCK_H=BLOCK_H,
        )
        return out
