import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(x_ptr, w_ptr, b_ptr, part_ptr,
                      C, HW, CMAX: tl.constexpr, TILES: tl.constexpr):
    pid = tl.program_id(0)
    tile = pid % TILES
    plane = pid // TILES
    b = plane // C
    c0 = plane % C

    hw_off = tile * TILES + tl.arange(0, 16)
    hw_mask = hw_off < HW

    best = tl.full((16,), float('-inf'), dtype=tl.float32)
    for k in tl.static_range(CMAX):
        ci = c0 + k
        ci = tl.where(k < (C - c0), ci, 0)
        wv = tl.load(w_ptr + ci)
        bv = tl.load(b_ptr + ci)
        xbase = ((b * C + ci) * HW) + hw_off
        vals = tl.load(x_ptr + xbase, mask=hw_mask, other=float('-inf'))
        y = tl.where(vals >= 0.0, vals * wv, vals * bv) + bv
        m = tl.max(tl.where(hw_mask, y, float('-inf')), 0)
        best = tl.maximum(best, m)

    outbase = (b * HW) + tile * TILES + tl.arange(0, 16)
    tl.store(part_ptr + outbase, best, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        dev = x.device

        x32 = x.contiguous().to(torch.float32)
        w32 = self.prelu.weight.data.to(torch.float32).contiguous()
        b32 = torch.full_like(w32, 1.0, dtype=torch.float32)

        part = torch.empty((B, C, HW), device=dev, dtype=torch.float32)

        TILES = (HW + 15) // 16
        CMAX = triton.next_power_of_2(C)

        grid = (B * C * TILES,)
        _prelu_max_kernel[grid](x32, w32, b32, part, C, HW,
                                CMAX=CMAX, TILES=TILES)

        res = torch.max(part, dim=1).values
        return res.reshape(B, H, W).to(x.dtype)
