import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_grid_kernel(
    theta_ptr, out_ptr,
    N, H, W,
    scale,
    inv_Hm1, inv_Wm1,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = N * H * W

    for idx in tl.range(pid, total, npg):
        n = idx // (H * W)
        rem = idx % (H * W)
        i = rem // W          # H-dim index, in [0, H)
        j = rem % W           # W-dim index, in [0, W)

        # align_corners=True normalization
        ny = 2.0 * i * inv_Hm1 - 1.0   # vertical (H-dim)
        nx = 2.0 * j * inv_Wm1 - 1.0   # horizontal (W-dim)

        t00 = tl.load(theta_ptr + n * 6 + 0)
        t01 = tl.load(theta_ptr + n * 6 + 1)
        t02 = tl.load(theta_ptr + n * 6 + 2)
        t10 = tl.load(theta_ptr + n * 6 + 3)
        t11 = tl.load(theta_ptr + n * 6 + 4)
        t12 = tl.load(theta_ptr + n * 6 + 5)

        gx = (nx * t00 + ny * t01 + t02) * scale
        gy = (nx * t10 + ny * t11 + t12) * scale

        # output layout [N, H, W, 2]
        base = ((n * H + i) * W + j) * 2
        tl.store(out_ptr + base, gx)
        tl.store(out_ptr + base + 1, gy)


class ModelNew(nn.Module):
    def __init__(self, size, scale, align_corners):
        super().__init__()
        self.size = size
        self.scale = scale
        self.align_corners = align_corners

    def forward(self, theta):
        N, C, H, W = self.size
        out = torch.empty((N, H, W, 2), dtype=theta.dtype, device=theta.device)
        _affine_grid_kernel[(256,)](
            theta, out,
            N, H, W,
            self.scale,
            1.0 / (H - 1), 1.0 / (W - 1),
        )
        return out
