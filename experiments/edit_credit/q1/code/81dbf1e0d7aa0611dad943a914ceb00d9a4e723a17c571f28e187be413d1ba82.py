import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    base = b * H * W
    h = tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    # load full H x W tile: element (h, w) at base + h*W + w
    x = tl.load(X + base + h[:, None] * W + w[None, :])
    # softmax over h (axis 0)
    x = x - tl.max(x, axis=0, keep_dims=True)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0, keep_dims=True)
    out = tl.exp(s)
    tl.store(Out + base + h[:, None] * W + w[None, :], out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        _softmax_exp_kernel[(batch,)](x, out, height, width,
                                      BLOCK_H=height, BLOCK_W=width)
        return out
