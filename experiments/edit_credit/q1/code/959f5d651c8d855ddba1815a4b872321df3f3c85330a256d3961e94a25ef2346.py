import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(X, Out, C, H, W, H_out, W_out, scale,
                          BLOCK: tl.constexpr):
    # each program handles one (n, c) plane
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    x_base = X + (n * C + c) * H * W

    # output tile over rows
    for oy0 in range(0, H_out, BLOCK):
        oy = oy0 + tl.arange(0, BLOCK)
        oy_mask = oy < H_out
        # bilinear source coords
        src_y = (oy + 0.5) * scale - 0.5
        top = tl.minimum(tl.floor(src_y).to(tl.int32), H - 2)
        top = tl.maximum(top, 0)
        fy = src_y - top
        fy = tl.where(oy_mask, fy, 0.0)

        for ox0 in range(0, W_out, BLOCK):
            ox = ox0 + tl.arange(0, BLOCK)
            ox_mask = ox < W_out
            src_x = (ox + 0.5) * scale - 0.5
            left = tl.minimum(tl.floor(src_x).to(tl.int32), W - 2)
            left = tl.maximum(left, 0)
            fx = src_x - left
            fx = tl.where(ox_mask, fx, 0.0)

            # load 2x2 neighbourhood: rows top, top+1 ; cols left, left+1
            # y index vector (BLOCK), x index vector (BLOCK)
            ty = top  # (BLOCK,)
            tx = left  # (BLOCK,)
            # top-left: [oy, ox] -> x_base[ty[oy], tx[ox]]
            tl_idx = (ty[:, None] * W + tx[None, :])
            tr_idx = (ty[:, None] * W + (tx + 1)[None, :])
            bl_idx = ((ty + 1)[:, None] * W + tx[None, :])
            br_idx = ((ty + 1)[:, None] * W + (tx + 1)[None, :])

            tl_v = tl.load(x_base + tl_idx)
            tr_v = tl.load(x_base + tr_idx)
            bl_v = tl.load(x_base + bl_idx)
            br_v = tl.load(x_base + br_idx)

            top_row = tl_v + (tr_v - tl_v) * fx[None, :]
            bot_row = bl_v + (br_v - bl_v) * fx[None, :]
            val = top_row + (bot_row - top_row) * fy[:, None]

            # gelu (erf form)
            gelu = 0.5 * val * (1.0 + tl.math.erf(val * 0.7071067811865476))

            out_idx = (n * C + c) * H_out * W_out + oy[:, None] * W_out + ox[None, :]
            mask2d = oy_mask[:, None] & ox_mask[None, :]
            tl.store(Out + out_idx, gelu, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        scale = self.scale_factor
        h_out = int(h * scale)
        w_out = int(w * scale)
        out = torch.empty((n, c, h_out, w_out), device=x.device, dtype=x.dtype)
        BLOCK = 64
        grid = (n * c,)
        _bilinear_gelu_kernel[grid](
            x, out, c, h, w, h_out, w_out, scale,
            BLOCK=BLOCK,
        )
        return out
