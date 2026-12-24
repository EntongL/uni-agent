import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    in_ptr, out_ptr,
    inH, inW, outH, outW,
    top, left,
    ROWS: tl.constexpr, COLS: tl.constexpr,
):
    r0 = tl.program_id(1) * ROWS
    c0 = tl.program_id(2) * COLS

    offs_r = r0 + tl.arange(0, ROWS)
    offs_c = c0 + tl.arange(0, COLS)
    r2 = offs_r[:, None]
    c2 = offs_c[None, :]

    ir = r2 - top
    ic = c2 - left

    in_valid = (r2 >= 0) & (r2 < outH) & (c2 >= 0) & (c2 < outW)
    src_valid = (ir >= 0) & (ir < inH) & (ic >= 0) & (ic < inW)

    safe_ir = tl.where(src_valid, ir, 0)
    safe_ic = tl.where(src_valid, ic, 0)

    val = tl.load(in_ptr + safe_ir * inW + safe_ic)
    sgn = tl.where(val > 0, 1, tl.where(val < 0, -1, 0))
    sgn = sgn.to(val.dtype)

    res = tl.where(src_valid, sgn, tl.zeros((), val.dtype))
    res = tl.where(in_valid, res, 0)

    tl.store(out_ptr + r2 * outW + c2, res)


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

        ROWS = 32
        COLS = 64
        grid = (
            N * C,
            triton.cdiv(outH, ROWS),
            triton.cdiv(outW, COLS),
        )
        _pad_sign_kernel[grid](
            x, out,
            H, W, outH, outW,
            top, left,
            ROWS=ROWS, COLS=COLS,
        )
        return out
