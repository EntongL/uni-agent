import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y,
                 M, H, W,
                 sh0, sh1,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * H * W)

    # decode flat index -> (m, h, w)
    w = offs % W
    hw = offs // W
    h = hw % H
    m = hw // H

    # torch.roll shifts=(sh0,sh1) dims=(0,1): y[m,h,w] = x[(m-sh0)%M, (h-sh1)%H, w]
    sm = (m - sh0) % M
    sh = (h - sh1) % H

    src = (sm * H + sh) * W + w
    val = tl.load(X + src)
    tl.store(Y + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        sh0 = int(self.shift[0])
        sh1 = int(self.shift[1])
        M, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        nprog = triton.cdiv(M * H * W, BLOCK_SIZE)
        _roll_kernel[(nprog,)](
            x, y, M, H, W, sh0, sh1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
