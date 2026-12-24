import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    X, Y,
    C, H, W,
    shift_h, shift_w,
    modulus,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_w = tl.cdiv(W, BLOCK)
    n_hw = H * n_w

    # fixed grid of 256 programs, loop tiles
    for base in range(pid, n_hw * C, tl.num_programs(0)):
        c = base // n_hw
        rem = base % n_hw
        h = rem // n_w
        w0 = (rem % n_w) * BLOCK

        # rolled source coords (mod wrap)
        src_h = (h - shift_h) % H
        src_w = (w0 - shift_w) % W

        offs = tl.arange(0, BLOCK)
        mask = offs < (W - w0)
        # per-element source width (with wrap)
        src_wi = (src_w + offs) % W

        ptr = X + (c * H + src_h) * W + src_wi
        x = tl.load(ptr, mask=mask)
        y = x - modulus * tl.floor(x / modulus)
        optr = Y + (c * H + h) * W + (w0 + offs)
        tl.store(optr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        _, _, H, W = x.shape
        shift_h = self.shift_amounts[0]
        shift_w = self.shift_amounts[1]
        C = x.shape[1]
        BLOCK = 128
        n_w = triton.cdiv(W, BLOCK)
        grid = (256,)
        _roll_fmod_kernel[grid](
            x, out,
            C, H, W,
            shift_h, shift_w,
            self.modulus,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
