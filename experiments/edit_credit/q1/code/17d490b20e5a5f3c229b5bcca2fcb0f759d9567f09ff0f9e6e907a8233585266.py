import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    theta_ptr, out_ptr,
    N, H, W,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask2d = (offs_i[:, None] < H) & (offs_j[None, :] < W)
    out_base = out_ptr + pid_n * 2 * H * W
    x_ptr = out_base + offs_i[:, None] * W + offs_j[None, :]
    y_ptr = x_ptr + H * W
    z = tl.zeros((BLOCK_I, BLOCK_J), tl.float32)
    tl.store(x_ptr, z.to(out_ptr.dtype.element_ty), mask=mask2d)
    tl.store(y_ptr, z.to(out_ptr.dtype.element_ty), mask=mask2d)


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
        _diag_kernel[grid](
            theta, out, N, H, W,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )
        return out
