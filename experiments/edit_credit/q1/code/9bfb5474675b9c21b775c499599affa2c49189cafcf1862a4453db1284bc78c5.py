import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_kernel(x_ptr, m_ptr, out_ptr, scaling_factor,
                B, C, H, W, R, RHW, RCHW, RCHW_HW,
                BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    HW = H * W
    off = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < RHW

    # out element linear index for (b, c, h, w)
    if R == 0:
        idx = pid_b * C * HW + pid_c * HW + off
    elif R == 1:
        idx = pid_b * C * HW + pid_c * HW + off
    elif R == 2:
        idx = (pid_b * C + pid_c) * HW + off
    else:
        idx = (pid_b * C + pid_c) * HW + off

    # m element linear index: same coords but reduced dim dropped
    if R == 0:
        midx = pid_c * HW + off
    elif R == 1:
        midx = pid_b * HW + off
    elif R == 2:
        midx = (pid_b * C + pid_c) * W + (off % W)
    else:
        midx = (pid_b * C + pid_c) * H + (off // W)

    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    m = tl.load(m_ptr + midx, mask=mask, other=0.0)
    out = (x * scaling_factor) * m
    tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        dims = int(self.dims.item() if torch.is_tensor(self.dims) else self.dims)

        x_max, _ = torch.max(x, dim=dims, keepdim=True)
        m = x_max.reshape(-1).contiguous()

        if dims == 0:
            RHW = C * H * W
            grid = (1, C, triton.cdiv(RHW, 256))
        elif dims == 1:
            RHW = B * H * W
            grid = (B, 1, triton.cdiv(RHW, 256))
        elif dims == 2:
            RHW = B * C * W
            grid = (B, C, triton.cdiv(RHW, 256))
        else:
            RHW = B * C * H
            grid = (B, C, triton.cdiv(RHW, 256))

        out = torch.empty_like(x)
        _mul_kernel[grid](x, m, out, self.scaling_factor,
                          B, C, H, W, dims, RHW, 0, 0, BLOCK_SIZE=256)
        return out
