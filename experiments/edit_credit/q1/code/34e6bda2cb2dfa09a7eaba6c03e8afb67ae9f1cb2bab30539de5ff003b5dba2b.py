import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, Out, B, H, W,
                       s0, s1, cond,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = B * H * W

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # torch.roll(x, shifts=(s0,s1), dims=(0,1)):
    #   flat = (batch*height, width); out[flat] = x[(flat - s0) % (B*H), width]
    bw = H * W
    flat = offs // W
    ow = offs % W

    sb = (flat - s0) % bw
    sh = (ow - s1) % W

    src = sb * W + sh

    xv = tl.load(X + src, mask=mask)
    yv = tl.where(xv > cond, xv, cond)
    tl.store(Out + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0, s1 = self.shift
        cond = self.condition_tensor.item()

        out = torch.empty_like(x)
        total = B * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _where_roll_kernel[grid](x, out, B, H, W, s0, s1, cond,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
