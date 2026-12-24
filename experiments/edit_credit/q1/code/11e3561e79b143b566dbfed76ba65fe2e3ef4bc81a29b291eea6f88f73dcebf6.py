import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(X, OUT, HW, SF, C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # 2D grid: (pid_hw, pid_b). SF is a Python float scalar.
    # Layout: [C, BLOCK_HW] tiles.
    pid_hw = tl.program_id(0)
    pid_b = tl.program_id(1)
    hw0 = pid_hw * BLOCK_HW
    hw_off = hw0 + tl.arange(0, BLOCK_HW)            # (BLOCK_HW,)
    hw_mask = hw_off < HW
    base = pid_b * C * HW
    offs = base + tl.arange(0, C)[:, None] * HW + hw_off[None, :]   # (C, BLOCK_HW)
    mask = tl.broadcast_to(hw_mask[None, :], (C, BLOCK_HW))
    x = tl.load(X + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)                          # (BLOCK_HW,)
    y = x * SF * x_max[None, :]
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape
        SF = self.scaling_factor
        if not isinstance(SF, float):
            SF = SF.item() if torch.is_tensor(SF) else float(SF)
        out = torch.empty_like(x)
        HW = H * W
        BLOCK_HW = 256
        grid = (triton.cdiv(HW, BLOCK_HW), B)
        _max_mul_kernel[grid](x, out, HW, SF, C=C, BLOCK_HW=BLOCK_HW)
        return out
