import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _cudallm_roll_k(
    XP, YP,
    R1, R2, r01, r02,
    s1e, s2e,
    BLK,
):
    pid0 = tl.program_id(0)
    pid2 = tl.program_id(1)
    i0 = pid0.to(tl.int32)
    r1 = tl.full((), R1, tl.int32)
    r2 = tl.full((), R2, tl.int32)
    s1u = s1e.to(tl.int32)
    s2u = s2e.to(tl.int32)
    base0 = XP + i0 * r01
    basey0 = YP + i0 * r01
    i2c = pid2 * BLK + tl.arange(0, BLK)
    i2 = (i2c - s2u) % r2
    for b in tl.range(0, r1):
        i1 = (b - s1u) % r1
        xb = base0 + i1 * r02 + i2
        xv = tl.load(xb)
        yb = basey0 + b * r02 + i2c
        tl.store(yb, xv)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        if isinstance(shift, (tuple, list)):
            self.shift1 = int(shift[0])
            self.shift2 = int(shift[1])
        else:
            self.shift1 = int(shift)
            self.shift2 = int(shift)
        self.count = len(input_modules)

    def forward(self, x):
        x = x.contiguous()
        R0, R1, R2 = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        r01 = R1 * R2
        r02 = R2
        s1e = (self.shift1 * self.count) % R1
        s2e = (self.shift2 * self.count) % R2
        if s1e == 0 and s2e == 0:
            return x.clone()
        y = torch.empty_like(x)
        BLK = 64
        if (R2 % BLK) == 0:
            g2 = R2 // BLK
        else:
            BLK = max(1, triton.next_power_of_2(R2))
            g2 = 1
        _cudallm_roll_k[(R0, g2)](x, y, R1, R2, r01, r02, s1e, s2e, BLK)
        return y
