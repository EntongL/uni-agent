import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Out,
                            B, H, W,
                            WBLK: tl.constexpr, HBLK: tl.constexpr):
    # One program handles a contiguous [WBLK x HBLK] block:
    #   rows = w (contiguous), cols = h (contiguous), b fixed by (row0,col0).
    # softmax over dim=1 (the H axis) then sigmoid, both kept in Triton.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    row0 = pid0 * WBLK
    col0 = pid1 * HBLK

    rw = tl.arange(0, WBLK)
    cc = tl.arange(0, HBLK)
    offs = row0 + rw
    hmask = cc < H

    x = tl.load(X + offs[:, None] + (col0 + cc)[None, :],
                mask=hmask[None, :], other=float("-inf"))

    xmax = tl.max(x, axis=1)
    e = tl.exp(x - xmax[:, None])
    s = tl.sum(e, axis=1)
    sm = e / s[:, None]
    y = tl.sigmoid(sm)
    tl.store(Out + offs[:, None] + (col0 + cc)[None, :], y, mask=hmask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        HBLK = max(triton.next_power_of_2(H), 1)
        WBLK = max(triton.next_power_of_2(W), 1)
        _softmax_sigmoid_kernel[(B * W // WBLK, HBLK)](
            x, out, B, H, W, WBLK=WBLK, HBLK=HBLK)
        return out
