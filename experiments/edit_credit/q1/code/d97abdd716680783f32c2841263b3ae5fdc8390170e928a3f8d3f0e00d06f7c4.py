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
    pid_i = tl.program_id(1)   # row index over H (dim2)
    pid_j = tl.program_id(2)   # col index over W (dim3)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)  # rows, 0..H-1
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)  # cols, 0..W-1

    mask_i = offs_i < H
    mask_j = offs_j < W
    mask2d = mask_i[:, None] & mask_j[None, :]

    # theta[n, r, c]
    base = theta_ptr + pid_n * 6
    t00 = tl.load(base + 0).to(tl.float32)
    t01 = tl.load(base + 1).to(tl.float32)
    t02 = tl.load(base + 2).to(tl.float32)
    t10 = tl.load(base + 3).to(tl.float32)
    t11 = tl.load(base + 4).to(tl.float32)
    t12 = tl.load(base + 5).to(tl.float32)

    # PyTorch affine_grid_generator: x (channel 0) is the horizontal/col
    # coordinate normalized by W; y (channel 1) is the vertical/row coordinate
    # normalized by H. align_corners=True -> half-pixel centers.
    if align_corners:
        col_norm = (2.0 * (offs_j + 0.5) / W - 1.0)  # x-axis, per col
        row_norm = (2.0 * (offs_i + 0.5) / H - 1.0)  # y-axis, per row
    else:
        col_norm = (2.0 * (offs_j + 0.5) / W - 1.0) * W
        row_norm = (2.0 * (offs_i + 0.5) / H - 1.0) * H

    col_norm = col_norm[None, :]  # (1, BLOCK_J)
    row_norm = row_norm[:, None]  # (BLOCK_I, 1)

    x = col_norm * t00 + row_norm * t01 + t02
    y = col_norm * t10 + row_norm * t11 + t12

    x = x * scale
    y = y * scale

    out_base = out_ptr + pid_n * 2 * H * W
    x_ptr = out_base + offs_i[:, None] * W + offs_j[None, :]
    y_ptr = x_ptr + H * W

    tl.store(x_ptr, x.to(out_ptr.dtype.element_ty), mask=mask2d)
    tl.store(y_ptr, y.to(out_ptr.dtype.element_ty), mask=mask2d)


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
