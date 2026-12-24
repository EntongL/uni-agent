import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(X, Out, N, C, H, W, s1, s2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * H * W
    mask = offs < total

    # Decode flat index -> (n, c, h, w)
    rem = offs
    w = rem % W
    rem2 = rem // W
    h = rem2 % H
    rem3 = rem2 // H
    c = rem3 % C
    n = rem3 // C

    # torch.roll(x, shifts=(s1, s2), dims=(2, 3)): out[n,c,h,w] = x[n,c,(h+s1)%H,(w+s2)%W]
    src_h = (h + s1) % H
    src_w = (w + s2) % W
    src_flat = ((n * C + c) * H + src_h) * W + src_w

    x = tl.load(X + src_flat, mask=mask).to(tl.float32)

    # Stable tanh in fp32: tanh(x) = 1 - 2/(e^{2x}+1), sign-split to avoid overflow.
    two_x = 2.0 * x
    pos = tl.where(x >= 0, 1.0 - 2.0 / (tl.exp(two_x) + 1.0), 0.0)
    neg = tl.where(x < 0, -1.0 + 2.0 / (tl.exp(-two_x) + 1.0), 0.0)
    y = (pos + neg).to(Out.dtype.element_ty)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        total = N * C * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_tanh_kernel[grid](x, out, N, C, H, W, 1, 2, BLOCK_SIZE=BLOCK_SIZE)
        return out
