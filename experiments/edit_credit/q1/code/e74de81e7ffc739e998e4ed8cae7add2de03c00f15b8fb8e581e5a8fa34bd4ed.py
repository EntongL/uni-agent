import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_grid_kernel(
    theta_ptr, out_ptr,
    H, W,
    scale,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask2d = (offs_i[:, None] < H) & (offs_j[None, :] < W)

    base = theta_ptr + pid_n * 6
    t00 = tl.load(base + 0).to(tl.float32)
    t01 = tl.load(base + 1).to(tl.float32)
    t02 = tl.load(base + 2).to(tl.float32)
    t10 = tl.load(base + 3).to(tl.float32)
    t11 = tl.load(base + 4).to(tl.float32)
    t12 = tl.load(base + 5).to(tl.float32)

    # row-major affine_grid_generator:
    #   row = t00*col + t01*row + t02
    #   col = t10*col + t11*row + t12
    # normalized coords in [-1, 1]
    col_norm = (2.0 * (offs_j + 0.5) / W - 1.0)[None, :]
    row_norm = (2.0 * (offs_i + 0.5) / H - 1.0)[:, None]

    row = (t00 * col_norm + t01 * row_norm + t02) * scale
    col = (t10 * col_norm + t11 * row_norm + t12) * scale

    out_base = out_ptr + pid_n * 2 * H * W
    row_ptr = out_base + offs_i[:, None] * W + offs_j[None, :]
    col_ptr = row_ptr + H * W
    tl.store(row_ptr, row.to(out_ptr.dtype.element_ty), mask=mask2d)
    tl.store(col_ptr, col.to(out_ptr.dtype.element_ty), mask=mask2d)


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
            theta, out, H, W, self.scale,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )
        return out
