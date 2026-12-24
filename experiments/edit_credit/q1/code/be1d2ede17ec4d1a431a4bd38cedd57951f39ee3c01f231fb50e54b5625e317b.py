import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_tan_kernel_v3(x_ptr, out_ptr, B, C, H, W, BLOCK_HW: tl.constexpr, BLOCK_C: tl.constexpr, V: tl.constexpr):
    # x shape: [B, C, H, W]; reduce min over dim=1 (C), keepdim -> [B, 1, H, W]
    # For a fixed (b, h, w), the C values are contiguous in memory.
    total_hw = H * W
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for idx in range(pid0, B * total_hw, num_progs * BLOCK_HW):
        b = idx // total_hw
        hw0 = idx % total_hw
        hw = hw0 + tl.arange(0, BLOCK_HW)
        hw_mask = hw < total_hw
        h = hw // W
        w = hw % W
        base = (b * C + h * W + w) * C
        c = tl.arange(0, BLOCK_C)
        c_mask = c < C
        vals = tl.load(x_ptr + base[:, None] + c[None, :], mask=hw_mask[:, None] & c_mask[None, :], other=float('inf'))
        m = tl.min(vals, axis=1)
        s = tl.math.sin(m)
        c2 = tl.math.cos(m)
        result = s / c2
        tl.store(out_ptr + b * total_hw + hw, result, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        grid = (256,)
        _min_tan_kernel_v3[grid](x, out, B, C, H, W, BLOCK_HW=64, BLOCK_C=128, V=3)
        return out
