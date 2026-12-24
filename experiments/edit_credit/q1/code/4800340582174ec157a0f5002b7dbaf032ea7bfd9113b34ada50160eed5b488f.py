import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(Y, B, H, W, HBLK: tl.constexpr):
    # In-place softmax(dim=1=H) then sigmoid.  One program per (b,w) column.
    # Loads are scalar element-addressed (X + b*H*W + h*W + w) to isolate the
    # vectorized multi-dim offset path; softmax math is done in Triton.
    pid = tl.program_id(0)
    b = pid // W
    w = pid % W
    base = Y + b * H * W + w

    cc = tl.arange(0, HBLK)
    hmask = cc < H
    xm = tl.zeros((HBLK,), tl.float32)
    for h in range(H):
        xv = tl.load(base + h * W)
        xm = tl.where(cc == h, xv, xm)

    xmax = tl.max(xm, axis=0)
    e = tl.exp(xm - xmax)
    s = tl.sum(e, axis=0)
    y = tl.sigmoid(e / s)
    for h in range(H):
        tl.store(base + h * W, tl.sum(tl.where(cc == h, y, 0.0), axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = x.contiguous().clone()
        B, H, W = y.shape
        HBLK = max(triton.next_power_of_2(H), 1)
        _softmax_sigmoid_kernel[(B * W,)](y, B, H, W, HBLK=HBLK)
        return y
