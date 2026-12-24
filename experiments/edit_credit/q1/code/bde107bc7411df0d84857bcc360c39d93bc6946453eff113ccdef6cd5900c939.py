import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    x_ptr,
    out_ptr,
    H,
    W,
    n_rows,
    shift_h,
    shift_w,
    modulus,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    total = n_rows * H * W
    # loop tiles with tl.num_programs(0)
    for base in range(pid * BLOCK, total, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total

        # last axis is W, second-to-last is H, remaining leading axes are rows
        w = idx % W
        hw = idx // W
        h = hw % H

        # torch.roll shifts along dims (-2, -1) with shifts (shift_h, shift_w)
        src_h = (h - shift_h) % H
        src_w = (w - shift_w) % W

        # compute source offset in 64-bit (idx is int64) to avoid int32 overflow
        src_idx = idx + (src_h - h) * W + (src_w - w)

        x = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        # torch.fmod(x, m) = x - m * trunc(x / m)
        # trunc toward zero: trunc(t) = floor(t) * sign(t)
        r = x / modulus
        q = tl.floor(r) * tl.where(r < 0, -1.0, 1.0)
        y = x - modulus * q
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        shift_h, shift_w = self.shift_amounts
        out = torch.empty_like(x)
        shape = x.shape
        W = shape[-1]
        H = shape[-2]
        n_rows = 1
        for s in shape[:-2]:
            n_rows = n_rows * s

        BLOCK = 1024
        grid = (256,)
        _roll_fmod_kernel[grid](
            x,
            out,
            H,
            W,
            n_rows,
            shift_h,
            shift_w,
            self.modulus,
            BLOCK=BLOCK,
        )
        return out
