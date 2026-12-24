import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    scale,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c) plane and loops over output rows/cols.
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    out_h = H * scale
    out_w = W * scale

    # Input plane base pointer
    plane = x_ptr + (n * C + c) * H * W

    # Loop over output rows
    for oy in range(0, out_h):
        # Bilinear: map output coord to input coord
        # PyTorch bilinear with align_corners=False:
        # in_y = (oy + 0.5) * (H / out_h) - 0.5
        in_y = (oy + 0.5) * (H / out_h) - 0.5
        y0 = tl.minimum(tl.maximum(in_y, 0.0), H - 1.0)
        y1 = tl.minimum(y0 + 1.0, H - 1.0)
        fy = y1 - y0
        y0i = tl.minimum(tl.floor(y0).to(tl.int32), H - 1)
        y1i = tl.minimum(y0i + 1, H - 1)

        for ox in range(0, out_w):
            in_x = (ox + 0.5) * (W / out_w) - 0.5
            x0 = tl.minimum(tl.maximum(in_x, 0.0), W - 1.0)
            x1 = tl.minimum(x0 + 1.0, W - 1.0)
            fx = x1 - x0
            x0i = tl.minimum(tl.floor(x0).to(tl.int32), W - 1)
            x1i = tl.minimum(x0i + 1, W - 1)

            v00 = tl.load(plane + y0i * W + x0i)
            v01 = tl.load(plane + y0i * W + x1i)
            v10 = tl.load(plane + y1i * W + x0i)
            v11 = tl.load(plane + y1i * W + x1i)

            top = v00 * (1.0 - fx) + v01 * fx
            bot = v10 * (1.0 - fx) + v11 * fx
            val = top * (1.0 - fy) + bot * fy

            # sigmoid
            result = tl.sigmoid(val)

            out_idx = (n * C + c) * out_h * out_w + oy * out_w + ox
            tl.store(out_ptr + out_idx, result)


@triton.jit
def _upsample_bilinear_sigmoid_kernel2d(
    x_ptr, out_ptr,
    N, C, H, W,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # 2D tiling: each program handles a (BLOCK_H x BLOCK_W) tile of one (n,c) plane
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    out_h = H * scale
    out_w = W * scale

    plane = x_ptr + (n * C + c) * H * W

    # Grid over output tiles
    num_tiles_h = tl.cdiv(out_h, BLOCK_H)
    tile_id = pid  # we'll use a single-dim grid of N*C*num_tiles_h*num_tiles_w
    # Actually let's use 2D grid via program_id(1)
    # But we only have 1D grid. Let's restructure.
    # Use pid to index into (n, c, tile_h, tile_w)
    # Simpler: use a separate kernel with 2D grid

    # For simplicity, just do the 1D loop version but with vectorized inner loop
    for oy in range(0, out_h):
        in_y = (oy + 0.5) * (H / out_h) - 0.5
        y0 = tl.minimum(tl.maximum(in_y, 0.0), H - 1.0)
        y1 = tl.minimum(y0 + 1.0, H - 1.0)
        fy = y1 - y0
        y0i = tl.minimum(tl.floor(y0).to(tl.int32), H - 1)
        y1i = tl.minimum(y0i + 1, H - 1)

        # Vectorized over x
        for ox_start in range(0, out_w, BLOCK_W):
            ox_offsets = ox_start + tl.arange(0, BLOCK_W)
            mask = ox_offsets < out_w

            in_x = (ox_offsets.to(tl.float32) + 0.5) * (W / out_w) - 0.5
            x0 = tl.minimum(tl.maximum(in_x, 0.0), W - 1.0)
            x1 = tl.minimum(x0 + 1.0, W - 1.0)
            fx = x1 - x0
            x0i = tl.minimum(tl.floor(x0).to(tl.int32), W - 1)
            x1i = tl.minimum(x0i + 1, W - 1)

            v00 = tl.load(plane + y0i * W + x0i, mask=mask, other=0.0)
            v01 = tl.load(plane + y0i * W + x1i, mask=mask, other=0.0)
            v10 = tl.load(plane + y1i * W + x0i, mask=mask, other=0.0)
            v11 = tl.load(plane + y1i * W + x1i, mask=mask, other=0.0)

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
        _upsample_bilinear_sigmoid_kernel2d[grid](
            x, out, N, C, H, W, scale,
            BLOCK_H=1, BLOCK_W=BLOCK_W,
        )
        return out
