import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(
    x_ptr,
    out_ptr,
    B, C, HW,
    C2,
    C2HW,
    CHW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C2 * HW
    mask = offs < total

    # Decompose flat output index into (b, c, hw)
    hw = offs % HW
    rem = offs // HW
    c = rem % C2
    b = rem // C2

    # Input flat indices
    a_idx = b * CHW + c * HW + hw
    b_idx = b * CHW + (c + C2) * HW + hw

    a = tl.load(x_ptr + a_idx, mask=mask, other=0.0)
    b_val = tl.load(x_ptr + b_idx, mask=mask, other=0.0)

    a = tl.log(a + 1.0)
    b_val = tl.log(b_val + 1.0)
    res = a * tl.sigmoid(b_val)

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
        CHW = C * HW

        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        total = B * C2 * HW
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _log1p_glu_kernel[grid](
            x, out, B, C, HW, C2, C2HW, CHW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
