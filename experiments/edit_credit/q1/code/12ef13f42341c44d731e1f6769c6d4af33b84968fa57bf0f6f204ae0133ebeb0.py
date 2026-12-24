import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(X, Y,
                      B, C, H, W,
                      SHIFT_H, SHIFT_W,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    # decompose flat index into (b, c, h, w)
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp2 = tmp // H
    c = tmp2 % C
    b = tmp2 // C

    # inverse roll: out[b,c,h,w] = in[b, c, (h-SHIFT_H)%H, (w-SHIFT_W)%W]
    # use C-safe positive modulo (negative % differs from Python's in C/Ascend)
    in_h = ((h - SHIFT_H) % H + H) % H
    in_w = ((w - SHIFT_W) % W + W) % W

    # rebuild flat source index
    in_idx = ((b * C + c) * H + in_h) * W + in_w
    x = tl.load(X + in_idx, mask=mask, other=0.0)
    y = tl.math.tanh(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        assert x.dim() == 4
        B, C, H, W = shape
        total = B * C * H * W

        y = torch.empty_like(x)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_tanh_kernel[grid](
            x, y,
            B, C, H, W,
            1, 2,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y


# Convenience mirrors of the reference test helpers.
batch_size = 1
channels = 1
height = 4
width = 4
x = torch.randn(batch_size, channels, height, width)


def get_inputs():
    return [x]


def get_init_inputs():
    return []
