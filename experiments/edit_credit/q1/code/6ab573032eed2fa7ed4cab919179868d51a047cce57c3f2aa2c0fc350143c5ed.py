import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_grid_kernel(theta_ptr, out_ptr, N, H, W, scale, align_corners,
                         BLOCK: tl.constexpr):
    # theta: (N, 2, 3)
    # out: (N, 2, H, W)
    n = tl.program_id(0)
    # grid of pixels: total H*W elements, each has 2 channels (x, y)
    total = H * W
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        y = idx // W
        x = idx % W
        # normalize to [-1, 1]
        if align_corners:
            nx = (2.0 * (x + 0.5) / W) - 1.0
            ny = (2.0 * (y + 0.5) / H) - 1.0
        else:
            nx = (2.0 * (x + 0.5) / W) - 1.0
            ny = (2.0 * (y + 0.5) / H) - 1.0
        # theta[n, 0, :] is (a00, a01, tx) for x
        # theta[n, 1, :] is (a10, a11, ty) for y
        a00 = tl.load(theta_ptr + n * 6 + 0)
        a01 = tl.load(theta_ptr + n * 6 + 1)
        tx = tl.load(theta_ptr + n * 6 + 2)
        a10 = tl.load(theta_ptr + n * 6 + 3)
        a11 = tl.load(theta_ptr + n * 6 + 4)
        ty = tl.load(theta_ptr + n * 6 + 5)
        gx = a00 * nx + a01 * ny + tx
        gy = a10 * nx + a11 * ny + ty
        # out layout: (N, 2, H, W) -> out[n, 0, y, x] = gx, out[n, 1, y, x] = gy
        out_base = n * 2 * H * W
        tl.store(out_ptr + out_base + y * W + x, gx * scale, mask=mask)
        tl.store(out_ptr + out_base + H * W + y * W + x, gy * scale, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size, scale, align_corners):
        super().__init__()
        self.size = size
        self.scale = scale
        self.align_corners = align_corners

    def forward(self, theta):
        N, _, H, W = self.size
        out = torch.empty((N, 2, H, W), dtype=theta.dtype, device=theta.device)
        BLOCK = 1024
        grid = (N,)
        _affine_grid_kernel[grid](
            theta, out, N, H, W, self.scale, self.align_corners,
            BLOCK=BLOCK,
        )
        return out
