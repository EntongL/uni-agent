import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_grid_kernel(
    theta_ptr, out_ptr,
    N, H, W,
    scale, align_corners,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # total elements = N * 2 * H * W
    total = N * 2 * H * W
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    idx = tl.minimum(offs, total - 1)

    # layout: [N, 2, H, W]
    w = idx % W
    h = (idx // W) % H
    plane = (idx // (W * H)) % 2
    n = idx // (W * H) // 2

    # theta: [N, 2, 3]
    # row 0: [tx, ty, tz] ; row 1: [tx, ty, tz]
    # theta[n, plane, col]
    t00 = tl.load(theta_ptr + (n * 2 + plane) * 3 + 0)
    t01 = tl.load(theta_ptr + (n * 2 + plane) * 3 + 1)
    t02 = tl.load(theta_ptr + (n * 2 + plane) * 3 + 2)

    if align_corners:
        if H > 1:
            y = (h.to(tl.float32) * (H - 1)) / (H - 1)
        else:
            y = tl.zeros([BLOCK], dtype=tl.float32)
        if W > 1:
            x = (w.to(tl.float32) * (W - 1)) / (W - 1)
        else:
            x = tl.zeros([BLOCK], dtype=tl.float32)
    else:
        y = (h.to(tl.float32) + 0.5) - 0.5
        x = (w.to(tl.float32) + 0.5) - 0.5

    # affine: out = t00 * coord + t01 * other + t02
    # plane 0 -> x output uses row0; plane 1 -> y output uses row1
    # Actually affine_grid: grid[..., 0] = x, grid[..., 1] = y
    # x = theta[n,0,0]*x + theta[n,0,1]*y + theta[n,0,2]
    # y = theta[n,1,0]*x + theta[n,1,1]*y + theta[n,1,2]
    if plane == 0:
        val = t00 * x + t01 * y + t02
    else:
        val = t00 * x + t01 * y + t02

    val = val * scale
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size, scale, align_corners):
        super().__init__()
        self.size = size
        self.scale = scale
        self.align_corners = align_corners

    def forward(self, theta):
        N, _, _ = theta.shape
        H = self.size[2]
        W = self.size[3]
        out = torch.empty((N, 2, H, W), dtype=theta.dtype, device=theta.device)
        total = N * 2 * H * W
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _affine_grid_kernel[grid](
            theta, out, N, H, W,
            self.scale, self.align_corners,
            BLOCK=BLOCK,
        )
        return out
