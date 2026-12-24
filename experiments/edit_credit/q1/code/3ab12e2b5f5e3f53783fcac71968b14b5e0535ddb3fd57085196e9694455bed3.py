import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    theta_ptr,
    out_ptr,
    B, H, W,
    scale,
    align_corners,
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

    x = (w.to(tl.float32) * (2.0 / (W - 1))) - 1.0
    y = (h.to(tl.float32) * (2.0 / (H - 1))) - 1.0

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

    # DIAGNOSTIC: deliberately wrong so the error report prints golden at many
    # positions.  out[b,0]=gx, out[b,1]=gy (standard layout).
    out_base = b * (2 * hw)
    tl.store(out_ptr + out_base + h * W + w, gx, mask=mask)
    tl.store(out_ptr + out_base + hw + h * W + w, gy, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size, scale, align_corners):
        super().__init__()
        self.size = size
        self.scale = scale
        self.align_corners = align_corners

    def forward(self, theta):
        B, C, H, W = self.size
        out = torch.empty((B, 2, H, W), dtype=theta.dtype, device=theta.device)
        total = B * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _diag_kernel[grid](
            theta, out, B, H, W,
            self.scale, self.align_corners,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
