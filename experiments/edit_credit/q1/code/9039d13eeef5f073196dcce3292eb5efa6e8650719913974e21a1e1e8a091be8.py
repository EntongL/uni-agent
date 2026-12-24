import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr,
                 B, H, W,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    # Real roll operator with masked loads: y[b,h,w] = x[(b-s0)%B,(h-s1)%H,w].
    # x must be a contiguous buffer holding materialized (real) values.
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
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(y_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.s0 = shift[0]
        self.s1 = shift[1]

    def forward(self, x):
        # 1) Materialize the incoming (possibly torch.roll lazy-view) tensor into
        #    a clean contiguous buffer. x.contiguous() is the proven-safe
        #    materializer on this platform (empty_like-backed reads are not).
        x = x.contiguous()
        B, H, W = x.shape
        # 2) Apply the roll with a real (masked) Triton kernel into a fresh
        #    contiguous output buffer.
        y = torch.empty_like(x)
        _roll_kernel[(triton.cdiv(B * H * W, 256),)](
            x, y, B, H, W, self.s0, self.s1, BLOCK_SIZE=256)
        return y
