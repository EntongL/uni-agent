import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_tan_kernel(x_ptr, out_ptr, B, C, H, W, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x shape: [B, C, H, W]; reduce min over dim=1 (C), keepdim -> [B, 1, H, W]
    total_hw = H * W
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for idx in range(pid0, B * total_hw, num_progs * BLOCK_HW):
        base = idx
        b = base // total_hw
        hw0 = base % total_hw
        hw = hw0 + tl.arange(0, BLOCK_HW)
        hw_mask = hw < total_hw
        h = hw // W
        w = hw % W
        hw_off = h * W + w
        acc = tl.full([BLOCK_HW], float('inf'), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            c_mask = c < C
            ptrs = x_ptr + (b * C + c)[:, None] * total_hw + hw_off[None, :]
            mask = c_mask[:, None] & hw_mask[None, :]
            vals = tl.load(ptrs, mask=mask, other=float('inf'))
            acc = tl.minimum(acc, tl.min(vals, axis=0))
        m = acc
        s = tl.math.sin(m)
        c = tl.math.cos(m)
        result = s / c
        tl.store(out_ptr + b * total_hw + hw_off, result, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        grid = (256,)
        _min_tan_kernel[grid](x, out, B, C, H, W, BLOCK_C=32, BLOCK_HW=128)
        return out
