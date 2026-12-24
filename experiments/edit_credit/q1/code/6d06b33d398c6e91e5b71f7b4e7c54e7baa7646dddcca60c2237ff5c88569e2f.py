import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    scale,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    out_h = H * scale
    out_w = W * scale

    plane = x_ptr + (n * C + c) * H * W

    # PyTorch bilinear align_corners=False:
    # src = (dst + 0.5) * (in_size / out_size) - 0.5
    # For scale=2: src = (dst + 0.5) * 0.5 - 0.5 = dst * 0.5 - 0.25
    # floor(src) gives the top-left pixel, frac gives the interpolation weight

    for oy in range(0, out_h):
        src_y = (oy + 0.5) * (H / out_h) - 0.5
        y0 = tl.floor(src_y).to(tl.int32)
        fy = src_y - y0
        # Clamp y0 to valid range
        y0 = tl.maximum(tl.minimum(y0, H - 1), 0)
        y1 = tl.minimum(y0 + 1, H - 1)

        for ox_start in range(0, out_w, BLOCK_W):
            ox_offsets = ox_start + tl.arange(0, BLOCK_W)
            mask = ox_offsets < out_w

            src_x = (ox_offsets.to(tl.float32) + 0.5) * (W / out_w) - 0.5
            x0 = tl.floor(src_x).to(tl.int32)
            fx = src_x - x0
            x0 = tl.maximum(tl.minimum(x0, W - 1), 0)
            x1 = tl.minimum(x0 + 1, W - 1)

            v00 = tl.load(plane + y0 * W + x0, mask=mask, other=0.0)
            v01 = tl.load(plane + y0 * W + x1, mask=mask, other=0.0)
            v10 = tl.load(plane + y1 * W + x0, mask=mask, other=0.0)
            v11 = tl.load(plane + y1 * W + x1, mask=mask, other=0.0)

            top = v00 * (1.0 - fx) + v01 * fx
            bot = v10 * (1.0 - fx) + v11 * fx
            val = top * (1.0 - fy) + bot * fy

            result = tl.sigmoid(val)

            out_idx = (n * C + c) * out_h * out_w + oy * out_w + ox_offsets
            tl.store(out_ptr + out_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        scale = self.scale_factor
        out_h = H * scale
        out_w = W * scale
        out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)

        BLOCK_W = 64
        grid = (N * C,)
        _upsample_bilinear_sigmoid_kernel[grid](
            x, out, N, C, H, W, scale,
            BLOCK_W=BLOCK_W,
        )
        return out
