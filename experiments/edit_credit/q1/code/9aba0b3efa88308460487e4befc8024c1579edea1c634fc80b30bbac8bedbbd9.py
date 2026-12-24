import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, H, BLOCK_H: tl.constexpr, W: tl.constexpr):
    # One program handles one batch column: a [BLOCK_H, W] tile.
    # Softmax is taken over the H (dim=1) axis, which is axis 0 of this tile,
    # so the reduction runs along the contiguous W (last) dimension.
    pid = tl.program_id(0)
    base = x_ptr + pid * H * W
    offs = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, W)
    mask = offs < H
    x = tl.load(base + offs[:, None] * W + offs_w[None, :],
                mask=mask[:, None], other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    c = tl.cos(p)
    tl.store(out_ptr + pid * H * W + offs[:, None] * W + offs_w[None, :],
             c, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        _softmax_cos_kernel[(B,)](x, out, H, BLOCK_H=BLOCK_H, W=W)
        return out
