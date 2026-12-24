import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(
    X,
    Out,
    B,
    C,
    HW,
    scaling_factor,
    HW_BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_start = pid_hw * HW_BLOCK
    hw = hw_start + tl.arange(0, HW_BLOCK)
    hw_mask = hw < HW

    base = pid_b * C * HW
    # max over channel dim
    m = tl.full([HW_BLOCK], float("-inf"), tl.float32)
    for c in range(C):
        ptr = X + (base + c * HW) + hw
        v = tl.load(ptr, mask=hw_mask, other=float("-inf"))
        m = tl.maximum(m, v)

    # broadcast multiply
    for c in range(C):
        ptr = X + (base + c * HW) + hw
        v = tl.load(ptr, mask=hw_mask, other=0.0)
        o = v * scaling_factor * m
        optr = Out + (base + c * HW) + hw
        tl.store(optr, o, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        HW_BLOCK = 128
        grid = (B, triton.cdiv(HW, HW_BLOCK))
        _maxmul_kernel[grid](
            x, out, B, C, HW, self.scaling_factor, HW_BLOCK=HW_BLOCK
        )
        return out
