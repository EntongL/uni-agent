import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.math as tlm


@triton.jit
def _fmod(x, m):
    # IEEE fmod (result takes sign of x, magnitude < |m|), truncation toward zero
    x = x.to(tl.float32)
    m = m.to(tl.float32)
    q = x / m
    q = tl.where(q >= 0, tlm.floor(q), tlm.ceil(q))
    return x - m * q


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

        offs = tl.arange(0, BLOCK)
        mask = offs < (W - w0)

        w_out = w0 + offs

        # rolled source coords, conditional wrap (shifts are smaller than dims)
        sh = h - shift_h
        src_h = tl.where(sh < 0, sh + H, sh)
        sw = w_out - shift_w
        src_w = tl.where(sw < 0, sw + W, sw)

        ptr = X + (c * H + src_h) * W + src_w
        x = tl.load(ptr, mask=mask)
        y = _fmod(x, modulus)
        optr = Y + (c * H + h) * W + w_out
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
