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
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_hw = tl.program_id(1)

    c0 = pid_c * BLOCK_C
    hw0 = pid_hw * BLOCK_HW

    c_off = c0 + tl.arange(0, BLOCK_C)
    hw_off = hw0 + tl.arange(0, BLOCK_HW)

    c_mask = c_off < C
    hw_mask = hw_off < HW
    mask = c_mask[:, None] & hw_mask[None, :]

    # x shape: (C, HW) contiguous. a = x[c], b = x[c + C/2]
    a_ptr = x_ptr + c_off[:, None] * HW + hw_off[None, :]
    b_ptr = a_ptr + (C // 2) * HW

    a = tl.load(a_ptr, mask=mask, other=0.0)
    b = tl.load(b_ptr, mask=mask, other=0.0)

    a = tl.log(a + 1.0)
    b = tl.log(b + 1.0)

    sig = tl.sigmoid(b)
    res = a * sig

    out_ptr = out_ptr + c_off[:, None] * HW + hw_off[None, :]
    tl.store(out_ptr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x2 = x.reshape(B, C, HW)
        out = torch.empty((B, C // 2, H, W), device=x.device, dtype=x.dtype)
        out2 = out.reshape(B, C // 2, HW)

        BLOCK_C = 16
        BLOCK_HW = 64

        grid = (B, triton.cdiv(C // 2, BLOCK_C), triton.cdiv(HW, BLOCK_HW))
        _log1p_glu_kernel[grid](x2, out2, C, HW, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
