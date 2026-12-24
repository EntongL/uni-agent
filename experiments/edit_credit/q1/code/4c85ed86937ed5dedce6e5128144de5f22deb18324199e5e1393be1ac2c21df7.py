import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    X,
    Y,
    total,
    H,
    W,
    shift_h,
    shift_w,
    modulus,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        # Row (H dim) and column (W dim) index for each flattened position.
        row = offs // W
        col = offs - row * W

        # torch.roll wraps: out[row, col] = in[(row - shift_h) % H, (col - shift_w) % W]
        sr = row - shift_h
        sc = col - shift_w
        src_row = sr - (sr // H) * H
        src_col = sc - (sc // W) * W
        src_off = src_row * W + src_col

        val = tl.load(X + src_off, mask=mask, other=0.0)
        # C-style fmod: x - m * trunc(x / m), trunc toward zero.
        q = val / modulus
        trunc = tl.where(q >= 0.0, tl.floor(q), -tl.floor(-q))
        out = val - modulus * trunc
        tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        x = x.contiguous()
        shift_h = self.shift_amounts[0]
        shift_w = self.shift_amounts[1]
        H = x.shape[-2]
        W = x.shape[-1]
        total = x.numel()
        y = torch.empty_like(x)

        BLOCK = 256
        grid = (256,)
        _roll_fmod_kernel[grid](
            x,
            y,
            total,
            H,
            W,
            shift_h,
            shift_w,
            self.modulus,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return y
