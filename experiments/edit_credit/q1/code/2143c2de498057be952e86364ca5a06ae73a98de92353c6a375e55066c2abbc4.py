import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_even_kernel(Xp, Yp, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    xf = x.to(tl.float32)
    pos = xf >= 0
    floor_pos = tl.floor(xf + 0.5)
    floor_neg = tl.floor(xf - 0.5) + 1.0
    res = tl.where(pos, floor_pos, floor_neg)
    # round-half-to-even: when the value is exactly a half-integer, force even
    is_half = (xf - (xf * 2.0)) == 0.5
    res_even = tl.where(is_half, 2.0 * tl.floor(xf * 0.5), res)
    out = res_even.to(x.dtype)
    tl.store(Yp + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _round_even_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
