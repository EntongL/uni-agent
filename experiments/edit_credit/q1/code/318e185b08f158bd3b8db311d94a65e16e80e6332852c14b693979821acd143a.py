import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    in_ptr, out_ptr,
    inH, inW, outH, outW,
    top, left,
    NP: tl.constexpr,  # N * C (plane count)
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    t = tl.arange(0, TILE)
    flat = pid * TILE + t

    p = flat // (outH * outW)
    rem = flat - p * (outH * outW)
    r = rem // outW
    c = rem - r * outW

    ir = r - top
    ic = c - left

    src_valid = (ir >= 0) & (ir < inH) & (ic >= 0) & (ic < inW)

    base_in = p * (inH * inW)
    base_out = p * (outH * outW)

    safe_ir = tl.where(src_valid, ir, 0)
    safe_ic = tl.where(src_valid, ic, 0)

    val = tl.load(in_ptr + base_in + safe_ir * inW + safe_ic)
    sgn = tl.where(val > 0, 1, tl.where(val < 0, -1, 0)).to(val.dtype)
    res = tl.where(src_valid, sgn, tl.zeros((), val.dtype))

    tl.store(out_ptr + base_out + r * outW + c, res)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        top, bot, left, right = self.value
        outH = H + top + bot
        outW = W + left + right
        out = torch.empty((N, C, outH, outW), device=x.device, dtype=x.dtype)

        TILE = 1024
        total = N * C * outH * outW
        grid = (triton.cdiv(total, TILE),)
        _pad_sign_kernel[grid](
            x, out,
            H, W, outH, outW,
            top, left,
            NP=N * C,
            TILE=TILE,
        )
        return out
