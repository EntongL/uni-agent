import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(
    X, Y,
    B, C, H, W,
    sH, sW,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    n = B * C * H * W
    mask = offs < n

    l = offs % W
    t = offs // W
    k = t % H
    t2 = t // H
    j = t2 % C
    i = t2 // C

    # torch.roll(x, shifts=(1,2), dims=(2,3)):
    # out[i,j,k,l] = x[i, j, (k-1)%H, (l-2)%W]
    src_k = (k - 1) % H
    src_l = (l - 2) % W

    # input index of x[i, j, src_k, src_l]
    src = (((i * C + j) * H + src_k) * W + src_l)

    x = tl.load(X + src, mask=mask)
    y = tl.math.tanh(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 4:
            B, C, H, W = shape
        else:
            B, C, H, W = 1, 1, 1, x.numel()
        n = x.numel()
        y = torch.empty_like(x)

        BLK = 128
        grid = (triton.cdiv(n, BLK),)
        _roll_tanh_kernel[grid](
            x, y,
            B, C, H, W,
            1, 2,
            BLK=BLK,
        )
        return y
