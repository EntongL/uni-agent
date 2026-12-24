import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(
    x_ptr, out_ptr,
    B, C, H, W,          # input dims
    OH, OW,              # output spatial dims = H+2, W+2
    pad_value,
    BLOCK_SIZE: tl.constexpr,
):
    # F.pad(x, (1, 1, 1, 1)) on a 4D (B, C, H, W) tensor pads ONLY the last
    # two dims (H, W) by 1 on each side. B and C are unchanged.
    # out shape = (B, C, H+2, W+2); border rows/cols = pad_value, interior = exp(x).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * OH * OW
    mask = offs < total

    # Decompose linear output index into (ob, oc, oh, ow)
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    oc = tmp % C
    ob = tmp // C

    # Interior: only the spatial coords carry the pad border.
    interior = (oh >= 1) & (oh < OH - 1) & (ow >= 1) & (ow < OW - 1)

    # Input spatial coords (strip the leading pad offset of 1)
    ih = oh - 1
    iw = ow - 1

    # Linear input index into x (shape B, C, H, W)
    in_lin = ((ob * C + oc) * H + ih) * W + iw

    safe_in_lin = tl.where(interior & mask, in_lin, 0)
    xv = tl.load(x_ptr + safe_in_lin, mask=interior & mask, other=0.0)
    ev = tl.exp(xv)

    val = tl.where(interior, ev, tl.full((), pad_value, dtype=xv.dtype))
    val = tl.where(mask, val, 0.0)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        OH, OW = H + 2, W + 2
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        total = B * C * OH * OW
        BLOCK_SIZE = 1024
        nprog = triton.cdiv(total, BLOCK_SIZE)
        _exp_pad_kernel[(nprog,)](
            x, out,
            B, C, H, W,
            OH, OW,
            self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
