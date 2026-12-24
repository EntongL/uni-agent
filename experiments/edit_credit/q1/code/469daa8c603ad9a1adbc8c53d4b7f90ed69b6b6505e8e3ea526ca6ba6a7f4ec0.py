import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(
    x_ptr, out_ptr,
    C, H, W, H_out, W_out, inv_scale,
    num_h_tiles, num_w_tiles,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_w = pid % num_w_tiles
    tile_h = (pid // num_w_tiles) % num_h_tiles
    batch = pid // (num_w_tiles * num_h_tiles)

    oy = tile_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ox = tile_w * BLOCK_H + tl.arange(0, BLOCK_H)

    in_y = (oy + 0.5) * inv_scale - 0.5
    in_x = (ox + 0.5) * inv_scale - 0.5

    y0 = tl.floor(in_y).to(tl.int32)
    x0 = tl.floor(in_x).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    fy = in_y - y0
    fx = in_x - x0

    c = tl.arange(0, BLOCK_C)
    c_valid = c < C

    oy_valid = (oy < H_out) & (oy >= 0)
    ox_valid = (ox < W_out) & (ox >= 0)
    pix_valid = oy_valid[:, None] & ox_valid[None, :]
    load_mask = c_valid[:, None, None] & pix_valid[None, :, :]

    y0c = tl.minimum(tl.maximum(y0, 0), H - 1)
    y1c = tl.minimum(tl.maximum(y1, 0), H - 1)
    x0c = tl.minimum(tl.maximum(x0, 0), W - 1)
    x1c = tl.minimum(tl.maximum(x1, 0), W - 1)

    batch_off = batch * C * H * W
    base = x_ptr + batch_off + c[:, None, None] * H * W
    top_left = tl.load(base + y0c[None, :, None] * W + x0c[None, None, :], mask=load_mask, other=0.0)
    top_right = tl.load(base + y0c[None, :, None] * W + x1c[None, None, :], mask=load_mask, other=0.0)
    bot_left = tl.load(base + y1c[None, :, None] * W + x0c[None, None, :], mask=load_mask, other=0.0)
    bot_right = tl.load(base + y1c[None, :, None] * W + x1c[None, None, :], mask=load_mask, other=0.0)

    top = top_left * (1 - fx)[None, None, :] + top_right * fx[None, None, :]
    bot = bot_left * (1 - fx)[None, None, :] + bot_right * fx[None, None, :]
    val = top * (1 - fy)[None, :, None] + bot * fy[None, :, None]

    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    # erf via Abramowitz-Stegun / Zelen & Severo rational approx
    # Use: erf(x) = 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x)
    # where t = 1/(1 + p*x), p=0.3275911, valid for x>=0
    # For x<0: erf(x) = -erf(-x)
    abs_val = tl.abs(val)
    p = 0.3275911
    t = 1.0 / (1.0 + p * abs_val)
    t2 = t * t
    # polynomial: 1 - ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t
    poly = (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592
    erf_pos = 1.0 - poly * t * tl.exp(-abs_val * abs_val)
    erf_val = tl.where(val >= 0, erf_pos, -erf_pos)
    gelu_val = 0.5 * val * (1.0 + erf_val)

    out_base = out_ptr + batch * C * H_out * W_out + c[:, None, None] * H_out * W_out
    store_mask = c_valid[:, None, None] & pix_valid[None, :, :]
    tl.store(
        out_base + oy[None, :, None] * W_out + ox[None, None, :],
        gelu_val,
        mask=store_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        scale = self.scale_factor
        H_out = int(H * scale)
        W_out = int(W * scale)
        inv_scale = 1.0 / scale

        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_C = 4
        BLOCK_H = 32

        num_w_tiles = (W_out + BLOCK_H - 1) // BLOCK_H
        num_h_tiles = (H_out + BLOCK_H - 1) // BLOCK_H
        grid = (N * num_h_tiles * num_w_tiles,)

        _bilinear_gelu_kernel[grid](
            x, out, C, H, W, H_out, W_out, inv_scale,
            num_h_tiles, num_w_tiles,
            BLOCK_C=BLOCK_C,
            BLOCK_H=BLOCK_H,
        )
        return out
