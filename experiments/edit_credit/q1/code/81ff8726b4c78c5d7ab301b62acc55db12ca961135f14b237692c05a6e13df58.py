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
    tmp = tmp // H
    c = tmp % C
    b = tmp // C

    # torch.roll(x, shifts=(SH,SW), dims=(2,3)):
    # out[b,c,h,w] = in[b,c,(h+SH)%H,(w+SW)%W]
    sh = (h + SH) % H
    sw = (w + SW) % W

    src = ((b * C + c) * H + sh) * W + sw
    # ceil in fp32 to match torch's fp32 reference, then cast to output dtype
    x = tl.load(X + src, mask=mask).to(tl.float32)
    y = tl.ceil(x).to(Y.dtype.element_ty)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        total = B * C * H * W
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        # torch.roll(x, shifts=(1,2), dims=(2,3)): dim2 shift=1, dim3 shift=2
        _ceil_roll_kernel[grid](x, y, B, C, H, W, 1, 2, BLOCK_SIZE=BLOCK_SIZE)
        return y
