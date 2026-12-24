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
    x_div,
    C,
    W,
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
    rem = offs % HW
    c = rem // W
    w = rem % W

    res = tl.full((BLOCK,), 0.0, dtype=x_ptr.dtype.element_ty)
    src = tl.full((BLOCK,), 0, dtype=tl.int32)

    m_x = mask & (c < x_div)
    v_x = tl.load(x_ptr + b * HW + rem, mask=m_x, other=0.0)
    res = tl.where(m_x, v_x, res)
    src = tl.where(m_x, 0, src)

    m1 = mask & (c >= x_div) & (c < x_div + s1)
    v1 = tl.load(t1_ptr + (c - x_div), mask=m1, other=0.0)
    res = tl.where(m1, v1, res)
    src = tl.where(m1, 1, src)

    m2 = mask & (c >= x_div + s1) & (c < x_div + s1 + s2)
    v2 = tl.load(t2_ptr + (c - x_div - s1), mask=m2, other=0.0)
    res = tl.where(m2, v2, res)
    src = tl.where(m2, 2, src)

    tl.store(out_ptr + b * C * HW + rem, res, mask=mask)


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
        divisor = self.divisor
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        HW = H * W
        BHW = B * HW
        BLOCK = 1024
        grid = (triton.cdiv(BHW, BLOCK),)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            C_in, C, W, HW, BHW, s1, s2,
            BLOCK=BLOCK,
        )
        return out
