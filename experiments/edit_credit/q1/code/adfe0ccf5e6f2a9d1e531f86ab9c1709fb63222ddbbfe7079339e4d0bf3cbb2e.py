import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Static per-tile: one program handles exactly one output tile of one plane.
    pid = tl.program_id(0)
    n_cols = out_w // BLOCK_W
    n_rows = out_h // BLOCK_H
    tiles_per_plane = n_rows * n_cols
    plane = pid // tiles_per_plane
    rem = pid % tiles_per_plane
    row = rem // n_cols
    col = rem % n_cols

    oh = row * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = col * BLOCK_W + tl.arange(0, BLOCK_W)
    ooh = oh[:, None]
    oow = ow[None, :]

    ih = (ooh.to(tl.float32)) / scale
    iw = (oow.to(tl.float32)) / scale
    h0 = ih.to(tl.int32)
    w0 = iw.to(tl.int32)
    h1 = tl.minimum(h0 + 1, in_h - 1)
    w1 = tl.minimum(w0 + 1, in_w - 1)
    dh = (ih - h0.to(tl.float32)).to(tl.float32)
    dw = (iw - w0.to(tl.float32)).to(tl.float32)

    xbase = plane * in_h * in_w
    v00 = tl.load(x_ptr + xbase + h0 * in_w + w0)
    v01 = tl.load(x_ptr + xbase + h0 * in_w + w1)
    v10 = tl.load(x_ptr + xbase + h1 * in_w + w0)
    v11 = tl.load(x_ptr + xbase + h1 * in_w + w1)

    top = v00 + (v01 - v00) * dw
    bot = v10 + (v11 - v10) * dw
    val = (top + (bot - top) * dh).to(tl.float32)

    a = val * val
    poly = (
        ((((((
            ((((((
                ((((-3.42956768563e-1 * a) + 2.45395957990) * a) - 5.37181165469)
                 * a) + 4.20201073058) * a) - 1.63033152612) * a)
             + 0.486322103037) * a) - 0.0539687758831) * a)
         + 0.00122078582678) * a) - 5.39706226016e-5) * a
    ) * a + 0.797884560803
    result = (val * poly).to(tl.float32)

    obase = plane * out_h * out_w
    tl.store(out_ptr + obase + ooh * out_w + oow,
             result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        b, c, h, w = x.shape
        scale = self.scale_factor
        out_h = int(h * scale)
        out_w = int(w * scale)
        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        n_rows = out_h // BLOCK_H
        n_cols = out_w // BLOCK_W
        tiles_per_plane = n_rows * n_cols

        MAX_GRID = 65535
        planes_per_launch = max(1, MAX_GRID // tiles_per_plane)

        total_planes = b * c
        for start in range(0, total_planes, planes_per_launch):
            end = min(start + planes_per_launch, total_planes)
            grid = ((end - start) * tiles_per_plane,)
            _upsample_bilinear_erf_kernel[grid](
                x, out, h, w, out_h, out_w, scale,
                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
                num_warps=4,
            )
        return out
