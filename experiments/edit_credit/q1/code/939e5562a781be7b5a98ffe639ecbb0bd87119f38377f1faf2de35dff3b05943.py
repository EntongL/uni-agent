import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_grid_kernel(
    theta_ptr, out_ptr,
    N, H, W,
    scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = N * H * W

    for idx in tl.range(pid, total, npg):
        n = idx // (H * W)
        rem = idx % (H * W)
        i = rem // W
        j = rem % W

        # align_corners=True normalization
        x = (2.0 * (i + 0.5) / W - 1.0)
        y = (2.0 * (j + 0.5) / H - 1.0)

        t00 = tl.load(theta_ptr + n * 6 + 0)
        t01 = tl.load(theta_ptr + n * 6 + 1)
        t02 = tl.load(theta_ptr + n * 6 + 2)
        t10 = tl.load(theta_ptr + n * 6 + 3)
        t11 = tl.load(theta_ptr + n * 6 + 4)
        t12 = tl.load(theta_ptr + n * 6 + 5)

        gx = (x * t00 + y * t01 + t02) * scale
        gy = (x * t10 + y * t11 + t12) * scale

        tl.store(out_ptr + ((n * 2 + 0) * H + i) * W + j, gx)
        tl.store(out_ptr + ((n * 2 + 1) * H + i) * W + j, gy)


class ModelNew(nn.Module):
    def __init__(self, size, scale, align_corners):
        super().__init__()
        self.size = size
        self.scale = scale
        self.align_corners = align_corners

    def forward(self, theta):
        N, C, H, W = self.size
        out = torch.empty((N, 2, H, W), dtype=theta.dtype, device=theta.device)
        _affine_grid_kernel[(256,)](
            theta, out,
            N, H, W,
            self.scale,
            BLOCK_SIZE=1,
        )
        return out
