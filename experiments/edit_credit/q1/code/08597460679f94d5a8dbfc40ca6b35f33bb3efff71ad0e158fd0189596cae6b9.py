import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _load_to_pad3_kernel(
    Xp, Pp,
    H, W, OH, OW,
    BLOCK_SIZE: tl.constexpr,
    padding_value,
):
    # one program per (b, h) input row of the 3-D tensor (rows contiguous)
    pid = tl.program_id(0)
    b = pid // H
    h = pid - b * H

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    src = Xp + (b * H + h) * W + offs
    x = tl.load(src, mask=mask, other=padding_value)

    dst = Pp + (b * OH + (h + 2)) * OW + 2 + offs
    tl.store(dst, x, mask=mask)


@triton.jit
def _flip_pad3_kernel(
    Pp, Yp,
    B, OH, OW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // OH
    r = pid - b * OH

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < OW

    src = Pp + (b * OH + r) * OW + offs
    p = tl.load(src, mask=mask)
    p2 = tl.reshape(p, (1, BLOCK_SIZE))
    fp = tl.flip(p2, [1])
    fp = tl.reshape(fp, (BLOCK_SIZE,))

    yb = B - 1 - b
    yr = OH - 1 - r
    dst = Yp + (yb * OH + yr) * OW + offs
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

        x3 = x.reshape(B, H * W)
        p3 = torch.full((B, OH * OW), self.padding_value, dtype=x.dtype, device=dev)
        y3 = torch.empty((B, OH * OW), dtype=x.dtype, device=dev)

        _load_to_pad3_kernel[(B * H, 1, 1)](x3, p3, H, W, OH, OW, BLOCK_SIZE=512,
                                             padding_value=self.padding_value)
        _flip_pad3_kernel[(B * OH, 1, 1)](p3, y3, B, OH, OW, BLOCK_SIZE=512)

        return y3.reshape(B, C, OH, OW)
