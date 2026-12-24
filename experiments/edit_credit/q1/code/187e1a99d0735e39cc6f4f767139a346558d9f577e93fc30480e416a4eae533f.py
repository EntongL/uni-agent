import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, H, W, BH: tl.constexpr, BW: tl.constexpr):
    # One program per row r (the batch dim). Row = (H, W) block.
    # Softmax reduces over dim1 = H; sigmoid applied per element.
    r = tl.program_id(0)
    h = tl.arange(0, BH)
    w = tl.arange(0, BW)
    off = r * H * W + h[:, None] * W + w[None, :]
    mask = (h[:, None] < H) & (w[None, :] < W)
    x = tl.load(X + off, mask=mask, other=float("-inf"))   # (BH, BW)
    mx = tl.max(x, 0)                                      # (BW,)
    e = tl.exp(x - mx[None, :])                            # (BH, BW)
    s = tl.sum(e, 0)                                       # (BW,)
    p = e / s[None, :]                                     # softmax over H
    y = p / (1.0 + p)                                      # sigmoid
    tl.store(Y + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, H, W = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        _softmax_sigmoid_kernel[(R,)](
            x, y, H, W,
            BH=triton.next_power_of_2(H),
            BW=triton.next_power_of_2(W),
        )
        return y
