import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr,
                 B, H, W,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    # 1D elementwise over the flattened tensor. Each output element y[b,h,w]
    # is read from x[(b-s0)%B, (h-s1)%H, w]. x is a contiguous buffer (the
    # incoming lazy view materialized by x.contiguous() before the call).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * H * W
    mask = offs < total

    w = offs % W
    t = offs // W
    h = t % H
    b = t // H

    bsrc = (b - s0) % B
    hsrc = (h - s1) % H

    src = (bsrc * H + hsrc) * W + w
    tl.store(y_ptr + offs, tl.load(x_ptr + src, mask=mask), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.s0 = shift[0]
        self.s1 = shift[1]

    def forward(self, x):
        # Materialize the incoming (possibly torch.roll lazy-view) tensor into a
        # clean contiguous buffer first so the Triton kernel reads real values.
        x = x.contiguous()
        B, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        _roll_kernel[(triton.cdiv(B * H * W, BLOCK_SIZE),)](
            x, y, B, H, W, self.s0, self.s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
