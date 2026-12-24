import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, H, BLOCK_H: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0)
    # x layout: (B, H, W), softmax over dim=1 (H), then cos
    base = x_ptr + pid * H * W
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    # load a tile of H rows: [BLOCK_H, W]
    x = tl.load(base + offs[:, None] * W + tl.arange(0, W)[None, :],
                mask=mask[:, None], other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    c = tl.cos(p)
    tl.store(out_ptr + pid * H * W + offs[:, None] * W + tl.arange(0, W)[None, :],
             c, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        if x.dim() == 3:
            B, H, W = x.shape
            BLOCK_H = triton.next_power_of_2(H)
            _softmax_cos_kernel[(B,)](x, out, H, BLOCK_H=BLOCK_H, W=W)
        else:
            out = torch.cos(torch.softmax(x, dim=self.dim))
        return out
