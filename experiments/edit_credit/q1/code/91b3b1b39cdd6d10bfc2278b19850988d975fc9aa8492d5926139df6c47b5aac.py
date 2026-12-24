import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_prelu_kernel(X, W, OUT,
                        M, C, HW,
                        BLOCK_M: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    # offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    # 3D grid: (m_block, c, hw_block)
    # X shape: (M, C, HW) where HW = 256*256
    x_ptrs = X + offs_m[:, None] * (C * HW) + pid_c * HW + offs_hw[None, :]
    x_mask = (offs_m[:, None] < M) & (offs_hw[None, :] < HW)

    x_vals = tl.load(x_ptrs, mask=x_mask, other=0.0)

    w_val = tl.load(W + pid_c)

    # PReLU: x if x > 0 else w * x
    prelu_vals = tl.where(x_vals > 0, x_vals, w_val * x_vals)
    # torch.where(x > 0, x, prelu(x)) = same as prelu_vals since prelu already does that
    out_vals = tl.where(x_vals > 0, x_vals, prelu_vals)

    out_ptrs = OUT + offs_m[:, None] * (C * HW) + pid_c * HW + offs_hw[None, :]
    tl.store(out_ptrs, out_vals, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = num_parameters

    def forward(self, x):
        x_shape = x.shape
        # x shape: (M, C, H, W) = (16, 3, 256, 256)
        M, C, H, W = x_shape
        HW = H * W
        x_3d = x.view(M, C, HW)
        out = torch.empty_like(x_3d)

        BLOCK_M = 4
        BLOCK_HW = 1024

        grid = (triton.cdiv(M, BLOCK_M), C, triton.cdiv(HW, BLOCK_HW))
        _where_prelu_kernel[grid](
            x_3d, self.prelu.weight, out,
            M, C, HW,
            BLOCK_M=BLOCK_M, BLOCK_HW=BLOCK_HW,
        )
        return out.view(x_shape)
