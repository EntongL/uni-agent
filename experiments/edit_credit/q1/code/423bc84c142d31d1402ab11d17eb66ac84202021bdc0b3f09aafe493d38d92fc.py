import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_roll_kernel(X, Y,
                      B, C, H, W,
                      SH, SW,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    # linear index -> (b, c, h, w)
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp2 = tmp // H
    c = tmp2 % C
    b = tmp2 // C

    # roll shifts (SH, SW) on dims (2, 3):
    # out[b,c,h,w] = in[b,c,(h-SH)%H,(w-SW)%W]
    sh = (h - SH) % H
    sw = (w - SW) % W

    src = ((b * C + c) * H + sh) * W + sw
    val = tl.load(X + src, mask=mask)
    val = tl.ceil(val)
    tl.store(Y + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        y = torch.empty_like(x)
        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_roll_kernel[grid](x, y, B, C, H, W, 1, 2, BLOCK_SIZE=BLOCK_SIZE)
        return y
