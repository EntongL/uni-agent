import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(Xp, Wp, Yp, C, HW, TILE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * C * HW
    wc = tl.load(Wp)
    hwp = tl.arange(0, TILE)
    for c in range(C):
        off = c * HW + hwp
        x = tl.load(Xp + base + off, mask=(hwp < HW), other=0.0)
        y = x * wc + tl.minimum(x, 0.0) * (1.0 - wc)
        tl.store(Yp + base + off, y, mask=(hwp < HW))


@triton.jit
def _l2norm_kernel(Yp, Op, HW, TILE: tl.constexpr):
    # one program per batch: flat contiguous [C*HW], reduce over axis 0
    pid = tl.program_id(0)
    base = pid * HW
    acc = tl.zeros((TILE,), dtype=Yp.dtype.element_ty)
    for start in tl.range(0, HW, TILE):
        offs = start + tl.arange(0, TILE)
        m = offs < HW
        y = tl.load(Yp + base + offs, mask=m, other=0.0)
        acc += y * y
    norm = tl.sqrt(acc + 1e-12)
    for start in tl.range(0, HW, TILE):
        offs = start + tl.arange(0, TILE)
        m = offs < HW
        y = tl.load(Yp + base + offs, mask=m, other=0.0)
        tl.store(Op + base + offs, y / norm, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        out = torch.empty_like(x)
        TILE = triton.next_power_of_2(HW)
        _prelu_kernel[(B,)](x, self.weight, y, C, HW, TILE=TILE)
        _l2norm_kernel[(B,)](y, out, HW, TILE=TILE)
        return out
