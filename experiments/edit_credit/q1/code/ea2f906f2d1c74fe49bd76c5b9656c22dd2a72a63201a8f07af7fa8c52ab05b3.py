import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(
    x_ptr,
    out_ptr,
    C,
    HW,
    C2HW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < C2HW

    # offs = b*C2HW + c*HW + hw  with c in [0, C/2)
    c = (offs // HW) % (C // 2)
    hw = offs % HW
    b = offs // C2HW

    base = b * C2HW + c * HW + hw
    a = tl.load(x_ptr + base, mask=mask, other=0.0)
    bval = tl.load(x_ptr + base + (C // 2) * HW, mask=mask, other=0.0)

    a = tl.log(a + 1.0)
    bval = tl.log(bval + 1.0)

    res = a * tl.sigmoid(bval)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        C2 = C // 2
        C2HW = C2 * HW
        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (triton.cdiv(B * C2HW, BLOCK),)
        _log1p_glu_kernel[grid](x, out, C, HW, C2HW, BLOCK=BLOCK)
        return out
