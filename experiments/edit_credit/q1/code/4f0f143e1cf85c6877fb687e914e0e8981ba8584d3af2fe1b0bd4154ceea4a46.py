import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Bilinear upsample (scale_factor) followed by GELU, all in Triton.
#
# Reference:
#   x = F.interpolate(x, scale_factor=sf, mode="bilinear")   # align_corners=False
#   x = F.gelu(x)                                             # default: erf form
#
# Bilinear source coordinate for output index j (align_corners=False, scale s):
#   (j + 0.5) * (H_in / H_out) - 0.5  ==  (j + 0.5) / s - 0.5   when H_out = s*H_in.
#
# GELU (exact, erf) matches torch F.gelu default:  0.5 * x * (1 + erf(x / sqrt(2))).
#
# Grid: one program per channel (num_prog = C, capped at 256). Each program
# loops over the (n, h) row tiles of the output spatial/batch domain,
# distributing tiles across the grid with a strided loop (t % num_prog == p).
# ---------------------------------------------------------------------------


@triton.jit
def _bilinear_gelu_kernel(
    X, Y,
    N, C, H_in, W_in, H_out, W_out,
    inv_s,               # 1.0 / scale_factor
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    p = tl.program_id(0)          # this program's channel
    num_prog = tl.num_programs(0)

    h_tiles = (H_out + BLOCK_H - 1) // BLOCK_H
    n_htiles = N * h_tiles

    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)

    ch_stride_in = H_in * W_in
    ch_stride_out = H_out * W_out

    for t in range(0, n_htiles, num_prog):
        if (t % num_prog) == p:
            n = t // h_tiles
            ht = t % h_tiles
            h = ht * BLOCK_H + h_off          # output row indices

            # Bilinear source coordinates (align_corners=False).
            fy = (h + 0.5) * inv_s - 0.5
            y0 = fy.to(tl.int32)
            y1 = y0 + 1
            wy = fy - y0.to(fy.dtype)

            fx = (w_off + 0.5) * inv_s - 0.5
            x0 = fx.to(tl.int32)
            x1 = x0 + 1
            wx = fx - x0.to(fy.dtype)

            # Clamp indices AND weights so masked lanes read in-bounds memory
            # with weight 0 (avoids any out-of-bounds read; result is masked anyway).
            h_ok = h < H_out
            y0c = tl.where(h_ok, y0, 0)
            y1c = tl.where(h_ok, y1, 0)
            wyw = tl.where(h_ok, wy, 0.0)
            y1c = tl.minimum(y1c, H_in - 1)

            x0c = tl.minimum(x0, W_in - 1)
            x1c = tl.minimum(x1, W_in - 1)

            base = n * C * ch_stride_in + p * ch_stride_in
            # Offsets: [BLOCK_H, BLOCK_W] for the 4 corner loads.
            off00 = base + y0c[:, None] * W_in + x0c[None, :]
            off01 = base + y0c[:, None] * W_in + x1c[None, :]
            off10 = base + y1c[:, None] * W_in + x0c[None, :]
            off11 = base + y1c[:, None] * W_in + x1c[None, :]

            # Load the four corners: each [BLOCK_H, BLOCK_W].
            v00 = tl.load(X + off00, mask=h_ok[:, None], other=0.0)
            v01 = tl.load(X + off01, mask=h_ok[:, None], other=0.0)
            v10 = tl.load(X + off10, mask=h_ok[:, None], other=0.0)
            v11 = tl.load(X + off11, mask=h_ok[:, None], other=0.0)

            # Bilinear blend.
            wy2 = wyw[:, None]
            wx2 = wx[None, :]
            top = v00 * (1.0 - wx2) + v01 * wx2
            bot = v10 * (1.0 - wx2) + v11 * wx2
            val = top * (1.0 - wy2) + bot * wy2

            # GELU (exact erf form, matches torch F.gelu default).
            val = 0.5 * val * (1.0 + tl.math.erf(val * 0.70710678118654752440))

            # Store into output [N, C, H_out, W_out].
            out_base = n * C * ch_stride_out + p * ch_stride_out
            o_off = out_base + h[:, None] * W_out + w_off[None, :]
            tl.store(Y + o_off, val, mask=h_ok[:, None])


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = float(scale_factor)
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H_in, W_in = x.shape
        s = self.scale_factor
        H_out = int(round(H_in * s))
        W_out = int(round(W_in * s))
        y = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)

        num_prog = min(C, 256)
        if num_prog < 1:
            num_prog = 1

        BLOCK_W = min(triton.next_power_of_2(W_out), 64)
        BLOCK_H = 4

        _bilinear_gelu_kernel[(num_prog,)](
            x, y,
            N, C, H_in, W_in, H_out, W_out,
            1.0 / s,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return y
