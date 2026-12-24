import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _load_to_pad_kernel(
    Xp, Pp,
    H, W, OH, OW,
    BLOCK_SIZE: tl.constexpr,
    padding_value,
):
    # one program per (b, h) input row of the single-channel tensor
    pid = tl.program_id(0)
    b = pid // H
    h = pid - b * H

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    src = Xp + (b * H + h) * W + offs
    x = tl.load(src, mask=mask, other=padding_value)

    # padded row-major buffer P[b, OH, OW]; input row h maps to padded row h+2, col 2..W+1
    dst = Pp + b * (OH * OW) + (h + 2) * OW + 2 + offs
    tl.store(dst, x, mask=mask)


@triton.jit
def _flip_pad2d_kernel(
    Pp, Yp,
    B, OH, OW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // OH
    r = pid - b * OH

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < OW

    src = Pp + b * (OH * OW) + r * OW + offs
    p = tl.load(src, mask=mask)
    p2 = tl.reshape(p, (1, OW))
    fp = tl.flip(p2, [1])          # reverse the width (height flipped by the b mapping below)
    fp = tl.reshape(fp, (OW,))

    yb = B - 1 - b                  # batch flip
    yr = OH - 1 - r                 # height flip
    dst = Yp + yb * (OH * OW) + yr * OW + offs
    tl.store(dst, fp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        OH = H + 4
        OW = W + 4
        dev = x.device
        p = torch.full((B, C, OH, OW), self.padding_value, dtype=x.dtype, device=dev)
        y = torch.empty((B, C, OH, OW), dtype=x.dtype, device=dev)

        _load_to_pad_kernel[(B * H, 1, 1)](x, p, H, W, OH, OW, BLOCK_SIZE=512,
                                            padding_value=self.padding_value)
        _flip_pad2d_kernel[(B * OH, 1, 1)](p, y, B, OH, OW, BLOCK_SIZE=512)
        return y
