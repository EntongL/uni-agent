import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_triu_elementwise(
    X, Out,
    TOTAL,           # total number of contiguous elements = B*C*H*W
    HW_PER_PLANE,    # H*W (size of one 2D plane)
    WCOL,            # W = number of columns in the plane
    BLOCK: tl.constexpr,
):
    # One program handles one contiguous BLOCK-sized chunk of the flattened
    # tensor. Each flat element e maps to a plane and, within that plane, a
    # (row i, col j) coordinate. triu(diagonal=1) keeps only j > i.
    blk = tl.program_id(0)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL

    e = offs                                   # linear flat index
    inplane = e % HW_PER_PLANE                 # position inside one [H, W] plane
    irow = inplane // WCOL                     # row within plane
    jcol = inplane % WCOL                      # col within plane
    keep = (jcol > irow) & mask

    xv = tl.load(X + offs, mask=mask)
    v = tl.minimum(tl.maximum(xv, 0.0), 6.0)   # ReLU6
    outv = tl.where(jcol > irow, v, 0.0)
    tl.store(Out + offs, outv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        TOTAL = B * C * HW
        out = torch.empty_like(x)

        BLOCK = 1024
        nblk_total = (TOTAL + BLOCK - 1) // BLOCK
        if nblk_total > 65535:
            nblk_total = 65535
        grid = (nblk_total,)
        _relu6_triu_elementwise[grid](
            x, out, TOTAL, HW, W, BLOCK=BLOCK,
        )
        return out.view(B, C, H, W)
