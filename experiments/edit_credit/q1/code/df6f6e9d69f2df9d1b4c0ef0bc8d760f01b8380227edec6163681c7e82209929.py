import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(
    x_ptr, w_ptr, out_ptr,
    B, C, HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    HWc = HW  # elements per (b,c) slice

    # map pid -> (b, c, tile)
    num_tiles = tl.cdiv(HWc, BLOCK_SIZE)
    c = (pid % C)
    rest = pid // C
    b = (rest // num_tiles)
    tile = (rest % num_tiles)

    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HWc

    base = b * (C * HWc) + c * HWc
    xp = x_ptr + base + offs
    x = tl.load(xp, mask=mask)

    # tanh(x) = 1 - 2 / (exp(2x) + 1)
    ex = tl.exp(2.0 * x)
    tanh_x = 1.0 - 2.0 / (ex + 1.0)

    # per-channel PReLU
    w = tl.load(w_ptr + c)
    result = tl.where(tanh_x > 0, tanh_x, w * tanh_x)

    tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_parameters))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        num_tiles = triton.cdiv(HW, BLOCK_SIZE)
        grid = (B * C * num_tiles,)
        _tanh_prelu_kernel[grid](
            x, self.weight, out,
            B, C, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
