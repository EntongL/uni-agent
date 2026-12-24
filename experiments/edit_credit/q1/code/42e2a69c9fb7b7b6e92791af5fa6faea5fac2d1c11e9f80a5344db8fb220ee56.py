import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(
    x_ptr,
    out_ptr,
    B, C, HW,
    C2HW,
    sxb, sxc, sxh,
    sob, soc, soh,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    hw_off = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    c_mask = c_off < (C // 2)
    hw_mask = hw_off < HW
    mask = c_mask[:, None] & hw_mask[None, :]

    # a = log1p(x[b, c, hw]); b = log1p(x[b, c + C/2, hw]); out[b, c, hw] = a * sigmoid(b)
    a_off = pid_b * sxb + c_off[:, None] * sxc + hw_off[None, :] * sxh
    b_off = a_off + (C // 2) * sxc
    a = tl.load(x_ptr + a_off, mask=mask, other=0.0)
    b = tl.load(x_ptr + b_off, mask=mask, other=0.0)

    a = tl.log(a + 1.0)
    b = tl.log(b + 1.0)
    res = a * tl.sigmoid(b)

    o_off = pid_b * sob + c_off[:, None] * soc + hw_off[None, :] * soh
    tl.store(out_ptr + o_off, res, mask=mask)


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

        BLOCK_C = 16
        BLOCK_HW = 64
        grid = (B, triton.cdiv(C2, BLOCK_C), triton.cdiv(HW, BLOCK_HW))
        _log1p_glu_kernel[grid](
            x, out, B, C, HW, C2HW,
            C2HW, HW, 1,
            C2HW, HW, 1,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
