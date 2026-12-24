import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_grid_kernel(
    theta_ptr, out_ptr,
    N, H, W,
    scale,
    align_corners,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = offs_i < H
    mask_j = offs_j < W
    mask2d = mask_i[:, None] & mask_j[None, :]

    # theta[n, r, c]
    base = theta_ptr + pid_n * 6
    t00 = tl.load(base + 0)
    t01 = tl.load(base + 1)
    t02 = tl.load(base + 2)
    t10 = tl.load(base + 3)
    t11 = tl.load(base + 4)
    t12 = tl.load(base + 5)

    if align_corners:
        i_norm = (2.0 * (offs_i + 0.5) / H - 1.0)
        j_norm = (2.0 * (offs_j + 0.5) / W - 1.0)
    else:
        i_norm = (2.0 * (offs_i + 0.5) / H - 1.0) * H
        j_norm = (2.0 * (offs_j + 0.5) / W - 1.0) * W

    i_norm = i_norm[:, None]
    j_norm = j_norm[None, :]

    x = i_norm * t00 + j_norm * t01 + t02
    y = i_norm * t10 + j_norm * t11 + t12

    x = x * scale
    y = y * scale

    out_base = out_ptr + pid_n * 2 * H * W
    x_ptr = out_base + offs_i[:, None] * W + offs_j[None, :]
    y_ptr = x_ptr + H * W

    tl.store(x_ptr, x, mask=mask2d)
    tl.store(y_ptr, y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, size, scale, align_corners):
        super().__init__()
        self.size = size
        self.scale = scale
        self.align_corners = align_corners

    def forward(self, theta):
        N, C, H, W = self.size
        out = torch.empty((N, 2, H, W), dtype=theta.dtype, device=theta.device)
        BLOCK_I = 32
        BLOCK_J = 32
        grid = (N, triton.cdiv(H, BLOCK_I), triton.cdiv(W, BLOCK_J))
        _affine_grid_kernel[grid](
            theta, out,
            N, H, W,
            self.scale,
            self.align_corners,
            BLOCK_I=BLOCK_I,
            BLOCK_J=BLOCK_J,
        )
        return out
