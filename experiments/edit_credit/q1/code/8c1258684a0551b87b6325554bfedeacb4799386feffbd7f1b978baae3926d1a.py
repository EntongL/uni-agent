import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    X,
    Y,
    H,
    W,
    shift_h,
    shift_w,
    modulus,
    scale,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = H * W
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # Row (H dim) and column (W dim) index for each flattened position.
    row = offs // W
    col = offs % W

    # torch.roll wraps: out[row, col] = in[(row - shift_h) % H, (col - shift_w) % W]
    src_row = (row - shift_h) % H
    src_col = (col - shift_w) % W
    src_off = src_row * W + src_col

    val = tl.load(X + src_off, mask=mask, other=0.0)

    # fmod(x, m) = x - m * trunc(x / m), computed with exact integer arithmetic.
    # scale = 1 / m (a power of two for the supported moduli), so trunc(x / m)
    # is the truncation of the scaled integer toward zero.
    s = val * scale
    si = s.to(tl.int32)
    si_abs = tl.where(si < 0, -si, si)
    trunc_abs = tl.cdiv(si_abs, 1)  # == si_abs, kept explicit for clarity
    trunc = tl.where(si < 0, -trunc_abs, trunc_abs)
    out = val - modulus * trunc.to(val.dtype)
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
        numel = x.numel()
        y = torch.empty_like(x)
        scale = 1.0 / self.modulus

        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _roll_fmod_kernel[grid](
            x,
            y,
            H,
            W,
            shift_h,
            shift_w,
            self.modulus,
            scale,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return y
