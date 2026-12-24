import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    B, C1, C2, C, HW,
    divisor,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    base = (b * C + c) * HW

    if c < C1:
        src = t1_ptr + (c % C1) * HW
        for start in range(0, HW, TILE):
            off = start + tl.arange(0, TILE)
            mask = off < HW
            vals = tl.load(src + off, mask=mask)
            tl.store(out_ptr + base + off, vals, mask=mask)
    elif c < C1 + C2:
        src = x_ptr + base
        for start in range(0, HW, TILE):
            off = start + tl.arange(0, TILE)
            mask = off < HW
            vals = tl.load(src + off, mask=mask) / divisor
            tl.store(out_ptr + base + off, vals, mask=mask)
    else:
        src = t2_ptr + ((c - C1 - C2) % C2) * HW
        for start in range(0, HW, TILE):
            off = start + tl.arange(0, TILE)
            mask = off < HW
            vals = tl.load(src + off, mask=mask)
            tl.store(out_ptr + base + off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, Cin, H, W = x.shape
        C1 = self.channels - Cin
        C2 = self.channels - Cin
        C = self.channels
        HW = H * W

        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        if B * C > 0:
            _div_cat_kernel[(B * C,)](
                x, self.tensor1, self.tensor2, out,
                B, C1, C2, C, HW,
                self.divisor,
                TILE=1024,
            )
        return out
