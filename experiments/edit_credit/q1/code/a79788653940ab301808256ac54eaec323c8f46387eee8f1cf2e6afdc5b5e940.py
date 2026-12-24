import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                      B, C, HW,
                      TILE_HW: tl.constexpr):
    pid0 = tl.program_id(0)   # b * HW + hw
    b = pid0 // HW
    hw = pid0 % HW

    hw0 = tl.arange(0, TILE_HW)
    hwmask = hw0 < HW

    best = tl.full((TILE_HW,), float('-inf'), dtype=tl.float32)

    for c in tl.static_range(C):
        base = ((b * C + c) * HW) + hw
        vals = tl.load(x_ptr + base + hw0, mask=hwmask, other=float('-inf'))
        wv = tl.load(w_ptr + c)
        bv = tl.load(b_ptr + c)
        pos = tl.max(tl.where(hwmask & (vals >= 0.0), vals * wv, float('-inf')), 0)
        neg = tl.max(tl.where(hwmask & (vals < 0.0), vals * bv, float('-inf')), 0)
        best = tl.maximum(best, tl.maximum(pos, neg) + bv)

    outbase = (b * HW) + hw
    tl.store(out_ptr + outbase + hw0, best, mask=hwmask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        dev = x.device

        out = torch.empty((B, H, W), device=dev, dtype=x.dtype)

        x32 = x.contiguous().to(torch.float32)
        w32 = self.prelu.weight.data.to(torch.float32).contiguous()
        b32 = torch.full_like(w32, 1.0, dtype=torch.float32)

        TILE_HW = 128
        while (HW % TILE_HW) != 0 and TILE_HW > 1:
            TILE_HW //= 2

        grid = (B * HW,)
        _prelu_max_kernel[grid](x32, w32, b32, out, B, C, HW, TILE_HW=TILE_HW)
        return out
