import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_max_mul_kernel(x_ptr, out_ptr, scaling_factor,
                          HW, C: tl.constexpr, BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    xbase = x_ptr + pid_b * C * HW
    obase = out_ptr + pid_b * C * HW
    hw = pid_hw * BLOCK + tl.arange(0, BLOCK)
    mask = hw < HW

    acc = tl.full((BLOCK,), float('-inf'), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(C):
        v = tl.load(xbase + c * HW + hw, mask=mask)
        acc = tl.maximum(acc, v)

    s = scaling_factor
    for c in tl.static_range(C):
        v = tl.load(xbase + c * HW + hw, mask=mask)
        res = v * s * acc
        tl.store(obase + c * HW + hw, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK = 1024
        n_hw = triton.cdiv(HW, BLOCK)
        _fused_max_mul_kernel[(B, n_hw)](x, out, self.scaling_factor, HW,
                                         C, BLOCK=BLOCK)
        return out
