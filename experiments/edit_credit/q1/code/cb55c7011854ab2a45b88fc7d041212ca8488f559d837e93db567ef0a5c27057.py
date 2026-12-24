import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_grid_generator_kernel(
    theta_ptr,
    out_ptr,
    B, H, W,
    scale,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * H * W
    mask = offs < total

    hw = H * W
    b = offs // hw
    rem = offs % hw
    h = rem // W
    w = rem % W

    # Normalized grid coordinates.  align_corners=True maps the first/last
    # pixel centers to -1/+1; align_corners=False maps them to -1+1/W, +1-1/W.
    if ALIGN_CORNERS:
        x = (w.to(tl.float32) * (2.0 / (W - 1))) - 1.0
        y = (h.to(tl.float32) * (2.0 / (H - 1))) - 1.0
    else:
        x = (w.to(tl.float32) * (2.0 / W)) - 1.0 + (1.0 / W)
        y = (h.to(tl.float32) * (2.0 / H)) - 1.0 + (1.0 / H)

    # theta[b] is a (2, 3) affine matrix; affine_grid_generator maps the
    # normalized grid coordinates to source coordinates: out = theta @ [x, y, 1].
    base = b * 6
    m00 = tl.load(theta_ptr + base + 0)
    m01 = tl.load(theta_ptr + base + 1)
    m02 = tl.load(theta_ptr + base + 2)
    m10 = tl.load(theta_ptr + base + 3)
    m11 = tl.load(theta_ptr + base + 4)
    m12 = tl.load(theta_ptr + base + 5)

    gx = m00 * x + m01 * y + m02
    gy = m10 * x + m11 * y + m12
    gx = gx * scale
    gy = gy * scale

    # Output layout (B, H, W, 2): out[b, h, w, 0] = gx, out[b, h, w, 1] = gy.
    out_base = b * hw
    tl.store(out_ptr + out_base + h * W + w, gx, mask=mask)
    tl.store(out_ptr + out_base + h * W + w + 1, gy, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size, scale, align_corners):
        super().__init__()
        self.size = size
        self.scale = scale
        self.align_corners = align_corners

    def forward(self, theta):
        B, C, H, W = self.size
        out = torch.empty((B, H, W, 2), dtype=theta.dtype, device=theta.device)
        total = B * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _affine_grid_generator_kernel[grid](
            theta, out, B, H, W,
            self.scale,
            ALIGN_CORNERS=bool(self.align_corners),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
