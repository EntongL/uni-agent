import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (Model.forward):
#   x -> ReLU6(x) -> torch.triu(x, diagonal=1)
# triu acts on the last two dims (H rows, W cols) of each (b, c) plane:
#   out[b, c, r, col] = relu6(x[b, c, r, col]) if col > r else 0
# We tile the (r, col) plane with a 2D block per (b*c) plane.


@triton.jit
def _relu6_triu_kernel(
    X,
    OUT,
    H, W,                 # last-two-dim shape of the 2D matrix (square here)
    C,                    # leading channels dim (flattened into planes with batch)
    PLANE_STRIDE,         # stride in elements between consecutive (b,c) planes
    ROW_STRIDE,           # stride for +1 row within a plane
    COL_STRIDE,           # stride for +1 col within a plane
    BM: tl.constexpr,     # block size along rows
    BN: tl.constexpr,     # block size along cols
    EVEN_HW: tl.constexpr,  # whether H and W are multiples of the tile dims
):
    plane = tl.program_id(0)      # which (b, c) plane
    pr = tl.program_id(1)         # row tile index
    pc = tl.program_id(2)         # col tile index

    r0 = pr * BM
    c0 = pc * BN

    # base pointer for this plane at (row=r0, col=c0)
    base = X + plane * PLANE_STRIDE

    rr = r0 + tl.arange(0, BM)[:, None]   # row coords (BM,1)
    cc = c0 + tl.arange(0, BN)[None, :]   # col coords (1,BN)

    off = rr * ROW_STRIDE + cc * COL_STRIDE   # (BM,BN) element offsets within plane

    if EVEN_HW:
        ptr = base + off
        xv = tl.load(ptr)
    else:
        rmask = rr < H
        cmask = cc < W
        valid = rmask & cmask
        ptr = base + off
        xv = tl.load(ptr, mask=valid, other=0.0)

    # ReLU6: clamp to [0, 6]
    xv = tl.maximum(xv, 0.0)
    xv = tl.minimum(xv, 6.0)

    # triu diagonal=1: keep where col > row, else 0
    keep = cc > rr                       # (BM,BN) broadcast of (1,BN) > (BM,1)
    xv = tl.where(keep, xv, 0.0)

    optr = OUT + plane * PLANE_STRIDE + off
    if EVEN_HW:
        tl.store(optr, xv)
    else:
        tl.store(optr, xv, mask=valid)


def _pick_block_rows_cols(H, W):
    # keep tiles reasonably sized; target total elems per block ~ a few thousand
    BM = 32
    BN = 32
    return BM, BN


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: [B, C, H, W] contiguous expected; flatten leading dims into planes
        B, C, H, W = x.shape
        planes = B * C
        x2 = x.reshape(planes, H, W)
        # ensure strides are simple by contiguity of the trailing plane
        xflat = x2.contiguous()

        out = torch.empty_like(xflat)

        BM, BN = _pick_block_rows_cols(H, W)

        PLANE_STRIDE = H * W
        ROW_STRIDE = W
        COL_STRIDE = 1
        EVEN_HW = (H % BM == 0) and (W % BN == 0)

        grid = (planes, triton.cdiv(H, BM), triton.cdiv(W, BN))
        _relu6_triu_kernel[grid](
            xflat, out,
            H, W, C,
            PLANE_STRIDE, ROW_STRIDE, COL_STRIDE,
            BM=BM, BN=BN, EVEN_HW=EVEN_HW,
        )

        return out.reshape(B, C, H, W)
