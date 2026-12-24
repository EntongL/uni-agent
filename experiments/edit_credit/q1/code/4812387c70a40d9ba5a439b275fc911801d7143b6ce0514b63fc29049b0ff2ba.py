import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    divisor_ptr,
    C_in,
    C,
    HW,
    BHW,
    s1,
    s2,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < BHW

    b = offs // HW
    r = offs - b * HW

    out_off = offs + b * (C - C_in) * HW
    div = tl.load(divisor_ptr)

    res = tl.full((BLOCK,), 0.0, dtype=x_ptr.dtype.element_ty)

    m_x = mask & (r < C_in * HW)
    v_x = tl.load(x_ptr + offs, mask=m_x, other=0.0)
    res = tl.where(m_x, v_x / div, res)

    m1 = mask & (r >= C_in * HW) & (r < (C_in + s1) * HW)
    v1 = tl.load(t1_ptr + ((r - C_in * HW) // HW), mask=m1, other=0.0)
    res = tl.where(m1, v1, res)

    m2 = mask & (r >= (C_in + s1) * HW) & (r < (C_in + s1 + s2) * HW)
    v2 = tl.load(t2_ptr + ((r - (C_in + s1) * HW) // HW), mask=m2, other=0.0)
    res = tl.where(m2, v2, res)

    tl.store(out_ptr + out_off, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C_in, H, W = x.shape
        C = self.channels
        s1 = self.tensor1.shape[0]
        s2 = self.tensor2.shape[0]
        divisor = torch.tensor(float(self.divisor), device=x.device, dtype=x.dtype)
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        HW = H * W
        BHW = B * HW
        BLOCK = 1024
        grid = (triton.cdiv(BHW, BLOCK),)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out, divisor,
            C_in, C, HW, BHW, s1, s2,
            BLOCK=BLOCK,
        )
        return out
