import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, H, W, BH: tl.constexpr, BW: tl.constexpr):
    # One program per row (r, w). Row reduction axis = dim1 = h.
    r = tl.program_id(0)
    w = tl.program_id(1)
    h = tl.arange(0, BH)
    off = r * H * W + h[:, None] * W + w
    mask = h[:, None] < H
    x = tl.load(X + off, mask=mask, other=float("-inf"))   # (BH,1)
    m = tl.max(x, 0)                                       # (1,)
    e = tl.exp(x - m)
    p = e / tl.sum(e, 0)
    y = p / (1.0 + p)
    tl.store(Y + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, H, W = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        _softmax_sigmoid_kernel[(R, W)](x, y, H, W,
                                        BH=triton.next_power_of_2(H),
                                        BW=triton.next_power_of_2(W))
        return y
