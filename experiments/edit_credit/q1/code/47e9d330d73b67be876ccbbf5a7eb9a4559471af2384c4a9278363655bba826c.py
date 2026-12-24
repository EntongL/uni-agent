import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(
    Xp, Wp, Op,
    C, HW,
    TILE_HW: tl.constexpr,
):
    b = tl.program_id(0)
    base = b * C * HW
    hw = tl.arange(0, TILE_HW)
    hw_mask = hw < HW

    acc = tl.zeros((TILE_HW,), dtype=Xp.dtype.element_ty)
    for c in range(C):
        wc = tl.load(Wp + c)
        x = tl.load(Xp + base + c * HW + hw, mask=hw_mask, other=0.0)
        y = x * wc + tl.minimum(x, 0.0) * (1.0 - wc)
        acc += y * y

    norm = tl.sqrt(acc + 1e-12)  # shape [TILE_HW]
    for c in range(C):
        wc = tl.load(Wp + c)
        x = tl.load(Xp + base + c * HW + hw, mask=hw_mask, other=0.0)
        y = x * wc + tl.minimum(x, 0.0) * (1.0 - wc)
        tl.store(Op + base + c * HW + hw, y / norm, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        TILE_HW = triton.next_power_of_2(HW)
        grid = (B,)
        _prelu_normalize_kernel[grid](x, self.weight, out, C, HW, TILE_HW=TILE_HW)
        return out
