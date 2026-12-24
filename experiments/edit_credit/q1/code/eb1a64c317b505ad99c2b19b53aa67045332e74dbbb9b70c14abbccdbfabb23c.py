import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(
    x_ptr,        # contiguous [B, C, HW], HW axis stride 1
    w_ptr,        # [C] float32
    out_ptr,      # [B, HW] float32
    HW: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)      # b*ntile + t  (one program per b and per HW tile)
    b = pid // ((HW + TILE - 1) // TILE)
    t = pid % ((HW + TILE - 1) // TILE)
    hw0 = t * TILE
    off = tl.arange(0, TILE)
    acc = tl.full((TILE,), float('-inf'), tl.float32)
    for c in tl.range(0, C):
        w = tl.load(w_ptr + c)
        idx = (b * C + c) * HW + hw0 + off
        x = tl.load(x_ptr + idx, mask=(hw0 + off) < HW, other=float('-inf'))
        y = tl.where(x > 0, x, x * w)          # F.PReLU elementwise
        acc = tl.maximum(acc, y)
    tl.store(out_ptr + b * HW + hw0 + off, acc, mask=(hw0 + off) < HW)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        x4 = x.contiguous()
        B, C, H, W = x4.shape
        HW = H * W
        out = torch.empty((B, HW), device=x4.device, dtype=x4.dtype)
        TILE = 256
        ntile = (HW + TILE - 1) // TILE
        _prelu_max_kernel[(B * ntile,)](x4, self.prelu.weight, out, HW, B, C, TILE)
        return out.view(B, H, W)
